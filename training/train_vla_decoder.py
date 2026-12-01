"""Predict eight future SigLIP embeddings from eight video frames and a caption.

Run from any directory; see train_kinetics_future.md for setup and usage.
The teacher never sees context frames; Qwen never sees target frames.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from tqdm.auto import tqdm
from transformers import (
    AutoProcessor, AutoImageProcessor, Qwen3VLForConditionalGeneration,
    SiglipVisionModel, get_cosine_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloaders.kinetics_dataloader import (
    KineticsCSVDataset, kinetics_collate_fn, ensure_frame_count,
)
from dataloaders.domino_dataloader import DominoDataset, domino_collate_fn

META_TOKEN = "<|future_metaquery|>"


def latest_checkpoint(output_dir):
    """Find the highest numbered checkpoint with a completed progress marker."""
    candidates = []
    for path in Path(output_dir).glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if not path.is_dir() or not suffix.isdigit():
            continue
        marker = path / "progress.json"
        try:
            progress = json.loads(marker.read_text())
        except (OSError, ValueError):
            continue
        if progress.get("step") == int(suffix):
            candidates.append((int(suffix), path))
    if not candidates:
        raise FileNotFoundError(f"No completed checkpoints found in {output_dir}")
    return str(max(candidates, key=lambda item: item[0])[1].resolve())


class MetaQueryEmbedding(nn.Module):
    """Replace repeated special-token embeddings with distinct learned queries.

    Keeping input_ids intact lets Qwen compute its native multimodal RoPE and
    visual masks. Gradients flow through the frozen backbone into the queries.
    """
    def __init__(self, base, token_id, count):
        super().__init__()
        self.base = base
        self.token_id = token_id
        self.count = count
        self.queries = nn.Parameter(torch.empty(count, base.weight.shape[1],
                                               dtype=torch.float32))
        nn.init.normal_(self.queries, std=0.02)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, input_ids):
        embeddings = self.base(input_ids)
        mask = input_ids.eq(self.token_id)
        indices = (mask.long().cumsum(-1) - 1).clamp(0, self.count - 1)
        return torch.where(mask.unsqueeze(-1), self.queries[indices].to(embeddings.dtype), embeddings)


class FutureHead(nn.Module):
    def __init__(self, input_dim, target_dim=768, width=768, heads=12, queries=16):
        super().__init__()
        self.project = nn.Linear(input_dim, width)
        self.query_positions = nn.Parameter(torch.randn(1, queries, width) * 0.02)
        self.future_positions = nn.Parameter(torch.randn(1, 8, width) * 0.02)
        self.bos = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.feedback = nn.Linear(target_dim, width)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.1,
                                       batch_first=True, norm_first=True),
            num_layers=2, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=0.1,
                                       batch_first=True, norm_first=True),
            num_layers=4, norm=nn.LayerNorm(width))
        self.output = nn.Linear(width, target_dim)

    @staticmethod
    def causal_mask(length, device):
        return torch.ones(length, length, device=device, dtype=torch.bool).triu(1)

    def forward(self, queries):
        memory = self.project(queries) + self.query_positions
        memory = self.encoder(memory, mask=self.causal_mask(memory.shape[1], memory.device))
        sequence = self.bos.expand(queries.shape[0], -1, -1)
        predictions = []
        # Free-running during training too: no ground-truth future embeddings
        # enter the decoder, and gradients flow through previous predictions.
        for step in range(8):
            hidden = self.decoder(
                sequence + self.future_positions[:, :step + 1], memory,
                tgt_mask=self.causal_mask(step + 1, sequence.device))
            prediction = self.output(hidden[:, -1])
            predictions.append(prediction)
            if step < 7:
                sequence = torch.cat((sequence, self.feedback(F.normalize(prediction, dim=-1))[:, None]), dim=1)
        return torch.stack(predictions, dim=1)


class FutureModel(nn.Module):
    def __init__(self, args, processor, dtype):
        super().__init__()
        loaded = Qwen3VLForConditionalGeneration.from_pretrained(
            args.qwen_model,
            torch_dtype=torch.float32 if args.finetune_qwen and dtype == torch.float16 else dtype,
            attn_implementation="sdpa")
        processor.tokenizer.add_special_tokens({"additional_special_tokens": [META_TOKEN]})
        loaded.resize_token_embeddings(len(processor.tokenizer))
        # Drop vocabulary projection: only the final backbone states are needed.
        self.backbone = loaded.model
        self.backbone.requires_grad_(args.finetune_qwen)
        self.backbone.config.use_cache = False
        self.finetune_qwen = args.finetune_qwen
        self.token_id = processor.tokenizer.convert_tokens_to_ids(META_TOKEN)
        self.num_queries = args.num_metaqueries
        self.backbone.set_input_embeddings(MetaQueryEmbedding(
            self.backbone.get_input_embeddings(), self.token_id, self.num_queries))
        if args.gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.head = FutureHead(self.backbone.config.text_config.hidden_size,
                               args.target_dim, args.width, args.heads, self.num_queries)

    def train(self, mode=True):
        super().train(mode)
        if not self.finetune_qwen:
            self.backbone.eval()
        return self

    def forward(self, inputs):
        mask = inputs["input_ids"].eq(self.token_id)
        if not torch.all(mask.sum(-1) == self.num_queries):
            raise ValueError("Each prompt must contain exactly num_metaqueries reserved tokens")
        states = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        queries = states[mask].reshape(states.shape[0], self.num_queries, -1)
        # Head parameters remain FP32; Accelerator autocasts its computations.
        return self.head(queries.float())


def make_inputs(batch, processor, device, num_queries):
    # Normalize the shared batch before slicing: teacher and student must use
    # the same corrected 16-frame sequence, including for short decoder output.
    batch["video"] = [ensure_frame_count(frames, 16) for frames in batch["video"]]
    messages, videos, metadata = [], [], []
    for frames, caption in zip(batch["video"], batch["label_str"]):
        if len(frames) != 16:
            raise ValueError(f"Expected 16 frames; received {len(frames)}")
        if META_TOKEN in caption:
            raise ValueError("Caption contains the reserved metaquery token")
        # Explicit predecoded video avoids any second temporal sampling pass.
        videos.append(np.stack([np.asarray(frame) for frame in frames[:8]]))
        metadata.append({"fps": 1.0, "total_num_frames": 8,
                         "frames_indices": list(range(8))})
        messages.append([{"role": "user", "content": [
            {"type": "video"},
            {"type": "text", "text": f"Caption: {caption}\nRepresent this video and its future."},
        ]}])
    texts = [processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
             + META_TOKEN * num_queries for message in messages]
    inputs = processor(text=texts, videos=videos, video_metadata=metadata,
                       do_sample_frames=False, padding=True, return_tensors="pt")
    return inputs.to(device)


@torch.no_grad()
def target_embeddings(batch, processor, teacher, device, chunk_size):
    frames = [frame for video in batch["video"] for frame in video[8:16]]
    outputs = []
    for start in range(0, len(frames), chunk_size):
        pixels = processor(images=frames[start:start + chunk_size], return_tensors="pt")["pixel_values"]
        pixels = pixels.to(device=device, dtype=next(teacher.parameters()).dtype)
        outputs.append(teacher(pixel_values=pixels).pooler_output.float())
    return torch.cat(outputs).reshape(len(batch["video"]), 8, -1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["kinetics", "domino"], default="kinetics")
    p.add_argument("--csv-path")
    p.add_argument("--video-dir")
    p.add_argument("--domino-root", help="Root containing extracted DOMINO video/ and instructions/ folders")
    p.add_argument("--caption-pool", choices=["seen", "unseen"], default="seen")
    p.add_argument("--domino-stride", type=int,
                   help="Optional frame stride; by default sample uniformly over each episode")
    p.add_argument("--output-dir", default="outputs/kinetics_future")
    p.add_argument("--qwen-model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--siglip-model", default="google/siglip-base-patch16-224")
    p.add_argument("--num-metaqueries", type=int, default=16)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--qwen-learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--mse-weight", type=float, default=1.0,
                   help="Weight of raw-embedding MSE added to cosine distance.")
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--teacher-chunk-size", type=int, default=8)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed-precision", choices=["no", "bf16", "fp16"], default="bf16")
    p.add_argument("--finetune-qwen", action="store_true")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", help="Accelerate checkpoint directory, or 'latest' within --output-dir")
    p.add_argument("--additional-steps", type=int,
                   help="After resuming, run this many extra updates with a fresh cosine LR schedule.")
    args = p.parse_args()
    if args.dataset == "kinetics" and (not args.csv_path or not args.video_dir):
        p.error("Kinetics requires --csv-path and --video-dir")
    if args.dataset == "domino" and not args.domino_root:
        p.error("DOMINO requires --domino-root")
    if args.domino_stride is not None and args.domino_stride < 1:
        p.error("--domino-stride must be positive")
    if args.additional_steps is not None and (not args.resume or args.additional_steps <= 0):
        p.error("--additional-steps requires --resume and a positive step count")
    for name in ("num_metaqueries", "width", "heads", "batch_size", "epochs", "max_steps",
                 "gradient_accumulation_steps", "teacher_chunk_size", "save_every"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.width % args.heads:
        p.error("width must be divisible by heads")
    if not math.isfinite(args.mse_weight) or args.mse_weight < 0:
        p.error("--mse-weight must be finite and nonnegative")
    return args


def main():
    args = parse_args()
    if args.resume == "latest":
        args.resume = latest_checkpoint(args.output_dir)
    accelerator = Accelerator(mixed_precision=args.mixed_precision,
                              gradient_accumulation_steps=args.gradient_accumulation_steps,
                              dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True))
    set_seed(args.seed)
    dtype = {"no": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.mixed_precision]
    processor = AutoProcessor.from_pretrained(args.qwen_model)
    processor.tokenizer.padding_side = "left"
    teacher_processor = AutoImageProcessor.from_pretrained(args.siglip_model)
    teacher = SiglipVisionModel.from_pretrained(args.siglip_model, torch_dtype=dtype)
    teacher.requires_grad_(False).eval().to(accelerator.device)
    args.target_dim = teacher.config.hidden_size
    model = FutureModel(args, processor, dtype)
    if args.dataset == "domino":
        dataset = DominoDataset(
            root=args.domino_root, num_frames=16, caption_pool=args.caption_pool,
            training=True, stride=args.domino_stride)
        collate_fn = domino_collate_fn
    else:
        dataset = KineticsCSVDataset(args.csv_path, args.video_dir, num_frames=16)
        collate_fn = kinetics_collate_fn
    if not len(dataset):
        raise ValueError(f"No matching {args.dataset} videos were found")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, collate_fn=collate_fn,
                        pin_memory=True)
    groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and
                    (n.startswith("head.") or n.endswith(".queries"))], "lr": args.learning_rate},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and
                    not (n.startswith("head.") or n.endswith(".queries"))], "lr": args.qwen_learning_rate},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    total_steps = min(args.max_steps, args.epochs * math.ceil(len(loader) / args.gradient_accumulation_steps))
    # One scheduler step per optimizer update, including under distributed training.
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)
    accelerator.register_for_checkpointing(scheduler)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        processor.save_pretrained(output / "processor")
        (output / "config.json").write_text(json.dumps(vars(args), indent=2))
    progress = {"step": 0, "epoch": 0, "batch": 0}
    if args.resume:
        accelerator.print(f"Resuming checkpoint: {args.resume}")
        accelerator.load_state(args.resume)
        progress = json.loads((Path(args.resume) / "progress.json").read_text())
    if args.additional_steps is not None:
        total_steps = progress["step"] + args.additional_steps
        # Retain weights and Adam moments, but restart LR: the old cosine
        # schedule may already have decayed to zero at its original endpoint.
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"]
        fresh_scheduler = get_cosine_schedule_with_warmup(
            optimizer, args.warmup_steps, args.additional_steps)
        scheduler.load_state_dict(fresh_scheduler.state_dict())
        updates_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
        args.epochs = max(args.epochs, progress["epoch"] +
                          math.ceil(args.additional_steps / updates_per_epoch) + 2)

    def save():
        path = output / f"checkpoint-{progress['step']}"
        accelerator.save_state(str(path))
        if accelerator.is_main_process:
            (path / "progress.json").write_text(json.dumps(progress))
        accelerator.wait_for_everyone()

    accelerator.print(f"Videos: {len(dataset)}; optimizer updates: {total_steps}")
    progress_bar = tqdm(
        total=total_steps,
        initial=progress["step"],
        desc="Training",
        unit="step",
        disable=not accelerator.is_main_process,
        dynamic_ncols=True,
    )
    for epoch in range(progress["epoch"], args.epochs):
        if progress["step"] >= total_steps:
            break
        model.train()
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        skip = progress["batch"] if epoch == progress["epoch"] else 0
        epoch_loader = accelerator.skip_first_batches(loader, skip) if skip else loader
        for batch_index, batch in enumerate(epoch_loader, start=skip):
            with accelerator.accumulate(model):
                inputs = make_inputs(batch, processor, accelerator.device, args.num_metaqueries)
                targets = target_embeddings(batch, teacher_processor, teacher,
                                             accelerator.device, args.teacher_chunk_size)
                with accelerator.autocast():
                    predictions = model(inputs)
                    cosine_loss = (1 - F.cosine_similarity(predictions.float(), targets, dim=-1)).mean()
                    mse_loss = F.mse_loss(predictions.float(), targets)
                    loss = cosine_loss + args.mse_weight * mse_loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            progress.update(epoch=epoch, batch=batch_index + 1)
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                progress["step"] += 1
                mean_loss, mean_cosine_loss, mean_mse_loss = accelerator.reduce(
                    torch.stack((loss.detach(), cosine_loss.detach(), mse_loss.detach())),
                    reduction="mean",
                ).tolist()
                progress_bar.set_postfix(
                    loss=f"{mean_loss:.5f}", cosine=f"{1-mean_cosine_loss:.5f}",
                    mse=f"{mean_mse_loss:.5f}",
                    refresh=False,
                )
                progress_bar.update(1)
                if progress["step"] % args.save_every == 0:
                    save()
                if progress["step"] >= total_steps:
                    break
        else:
            progress.update(epoch=epoch + 1, batch=0)
    progress_bar.close()
    save()
    accelerator.end_training()


if __name__ == "__main__":
    main()
