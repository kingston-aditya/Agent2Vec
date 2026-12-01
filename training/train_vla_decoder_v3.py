"""DINOv3 future-feature prediction with an ALWAYS frozen Qwen language model.

See train_kinetics_future_v3.md. Reuses the existing Kinetics CSV inventory and
metaquery embedding approach; does not modify the original trainer.
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import decord
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from tqdm.auto import tqdm
from transformers import (AutoProcessor, AutoImageProcessor,
                          Qwen3VLForConditionalGeneration, AutoModel,
                          get_cosine_schedule_with_warmup)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloaders.kinetics_dataloader import KineticsCSVDataset

META_TOKEN = '<|future_metaquery|>'


def latest_checkpoint(output_dir):
    """Select the highest step with a valid end-of-save progress marker."""
    candidates = []
    for path in Path(output_dir).glob('checkpoint-*'):
        suffix = path.name[len('checkpoint-'):]
        if not path.is_dir() or not suffix.isdigit():
            continue
        try:
            progress = json.loads((path / 'progress.json').read_text())
        except (OSError, ValueError):
            continue
        if isinstance(progress, dict) and progress.get('step') == int(suffix):
            candidates.append((int(suffix), path))
    if not candidates:
        raise FileNotFoundError(f'No completed checkpoints found in {output_dir}')
    return str(max(candidates, key=lambda item: item[0])[1].resolve())


def resolve_resume_path(resume, output_dir):
    if not resume:
        return None
    if resume == 'latest':
        return latest_checkpoint(Path(os.path.expandvars(output_dir)).expanduser())
    path = Path(os.path.expandvars(resume)).expanduser().absolute()
    if not path.is_dir():
        raise FileNotFoundError(
            f'Resume directory does not exist: {path}\n'
            f'Working directory: {Path.cwd()}\n'
            'Pass --resume latest with the original --output-dir, or an existing '
            'absolute checkpoint directory such as /path/to/run/checkpoint-500.')
    if not (path / 'progress.json').is_file():
        # Also accept the run directory and find its latest child checkpoint.
        return latest_checkpoint(path)
    return str(path)


class MetaQueryEmbedding(nn.Module):
    """Inject distinct FP32 learned queries while preserving multimodal IDs."""
    def __init__(self, base, token_id, count):
        super().__init__()
        self.base, self.token_id, self.count = base, token_id, count
        self.queries = nn.Parameter(torch.randn(count, base.weight.shape[1]) * .02)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, input_ids):
        embeddings = self.base(input_ids)
        mask = input_ids.eq(self.token_id)
        index = (mask.long().cumsum(-1) - 1).clamp(0, self.count - 1)
        return torch.where(mask.unsqueeze(-1), self.queries[index].to(embeddings.dtype), embeddings)


def temporal_indices(total, fps, interval, training):
    """Sample 16 positions, repeating frames when fewer than 16 exist."""
    if total < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video metadata: total={total}, fps={fps}")
    if total < 16:
        return [i * total // 16 for i in range(16)]
    stride = min(max(1, round(fps * interval)), (total - 1) // 15)
    span = 15 * stride
    max_start = max(0, total - 1 - span)
    start = random.randint(0, max_start) if training else max_start // 2
    return [start + i * stride for i in range(16)]


class TemporalKinetics(Dataset):
    def __init__(self, samples, interval, training):
        self.samples, self.interval, self.training = samples, interval, training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        reader = decord.VideoReader(item['video_path'], ctx=decord.cpu(0),
                                    width=224, height=224, num_threads=1)
        fps = float(reader.get_avg_fps())
        indices = temporal_indices(len(reader), fps, self.interval, self.training)
        frames = [Image.fromarray(frame) for frame in reader.get_batch(indices).asnumpy()]
        # Time measured from context start, based on actual decoded frame indices.
        times = [(i - indices[0]) / fps for i in indices]
        return {'video': frames, 'caption': f"the person is doing {item['label_str']}",
                'times': times, 'fps': fps, 'indices': [i - indices[0] for i in indices],
                'filename': item['filename']}


def collate(batch):
    return {key: [item[key] for item in batch] for key in batch[0]}


def split_samples(samples, fraction, seed):
    # Group by YouTube ID, preventing clips of the same source crossing splits.
    ids = sorted({sample['youtube_id'] for sample in samples})
    if len(ids) < 2:
        raise ValueError('Need at least two source videos for a held-out split')
    random.Random(seed).shuffle(ids)
    heldout = set(ids[:max(1, min(len(ids) - 1, round(len(ids) * fraction)))])
    return ([s for s in samples if s['youtube_id'] not in heldout],
            [s for s in samples if s['youtube_id'] in heldout])


class ParallelFutureHead(nn.Module):
    def __init__(self, input_dim, target_dim, width, heads, queries, grid):
        super().__init__()
        self.spatial_tokens = 1 + grid * grid  # pooled semantic token + local grid
        self.project = nn.Linear(input_dim, width)
        self.meta_positions = nn.Parameter(torch.randn(1, queries, width) * .02)
        self.horizon_queries = nn.Parameter(torch.randn(1, 8, width) * .02)
        self.time_embed = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=.1,
                                       batch_first=True, norm_first=True),
            2, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=.1,
                                       batch_first=True, norm_first=True),
            4, norm=nn.LayerNorm(width))
        self.output = nn.Linear(width, self.spatial_tokens * target_dim)
        self.target_dim = target_dim

    def encode(self, registers):
        # Registers summarize observed context: no causal mask between them.
        return self.encoder(self.project(registers.float()) + self.meta_positions)

    def forward(self, registers, future_offsets):
        memory = self.encode(registers)
        queries = self.horizon_queries + self.time_embed(future_offsets.float().unsqueeze(-1))
        # All eight horizons predicted in one decoder pass. No target inputs.
        hidden = self.decoder(queries, memory)
        return self.output(hidden).reshape(hidden.shape[0], 8, self.spatial_tokens, self.target_dim)


class SpatialFutureModel(nn.Module):
    def __init__(self, args, processor, dtype, target_dim):
        super().__init__()
        loaded = Qwen3VLForConditionalGeneration.from_pretrained(
            args.qwen_model, torch_dtype=dtype, attn_implementation='sdpa')
        processor.tokenizer.add_special_tokens({'additional_special_tokens': [META_TOKEN]})
        loaded.resize_token_embeddings(len(processor.tokenizer))
        self.backbone = loaded.model
        self.backbone.requires_grad_(False)
        self.backbone.config.use_cache = False
        self.token_id = processor.tokenizer.convert_tokens_to_ids(META_TOKEN)
        self.num_queries = args.num_metaqueries
        self.backbone.set_input_embeddings(MetaQueryEmbedding(
            self.backbone.get_input_embeddings(), self.token_id, self.num_queries))
        if args.gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
        self.head = ParallelFutureHead(self.backbone.config.text_config.hidden_size,
                                      target_dim, args.width, args.heads,
                                      args.num_metaqueries, args.spatial_grid)
        # Only the newly injected queries are trainable inside the backbone.
        assert not any(p.requires_grad for name, p in self.backbone.named_parameters()
                       if not name.endswith('.queries'))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if mode:
            # Enable checkpointing in frozen language layers without enabling
            # parameter gradients or dropout. Frozen weights still transmit grads.
            self.backbone.language_model.train()
            for module in self.backbone.language_model.modules():
                if isinstance(module, nn.Dropout):
                    module.eval()
        return self

    def forward(self, inputs, future_offsets, return_features=False):
        mask = inputs['input_ids'].eq(self.token_id)
        if not torch.all(mask.sum(-1) == self.num_queries):
            raise ValueError('Reserved metaquery token count mismatch')
        states = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        registers = states[mask].reshape(states.shape[0], self.num_queries, -1)
        if return_features:
            return self.head.encode(registers)  # [B, num_metaqueries, width]
        return self.head(registers, future_offsets)


def make_inputs(batch, processor, device, count, mode='normal', caption_dropout=0.):
    messages, videos, metadata = [], [], []
    for frames, caption, fps, indices, times in zip(
            batch['video'], batch['caption'], batch['fps'], batch['indices'], batch['times']):
        if META_TOKEN in caption:
            raise ValueError('Caption contains reserved metaquery token')
        if mode == 'video_only' or random.random() < caption_dropout:
            caption = ''
        content = []
        if mode != 'caption_only':
            context = frames[:8]
            if mode == 'shuffled':
                # Deterministic permutation, without modifying frames or timestamps.
                context = [context[i] for i in (7, 0, 5, 2, 6, 1, 4, 3)]
            videos.append(np.stack([np.asarray(frame) for frame in context]))
            metadata.append({'fps': fps, 'total_num_frames': indices[7] + 1,
                             'frames_indices': indices[:8]})
            content.append({'type': 'video'})
        offsets = ', '.join(f'{t - times[7]:.3f}' for t in times[8:])
        content.append({'type': 'text', 'text': (
            f'Caption: {caption}\nPredict future visual states at offsets '
            f'[{offsets}] seconds after the final observed frame.')})
        messages.append([{'role': 'user', 'content': content}])
    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             + META_TOKEN * count for m in messages]
    kwargs = dict(text=texts, padding=True, return_tensors='pt')
    if videos:
        kwargs.update(videos=videos, video_metadata=metadata, do_sample_frames=False)
    return processor(**kwargs).to(device)


def future_offsets(batch, device):
    times = torch.tensor(batch['times'], dtype=torch.float32, device=device)
    return times[:, 8:] - times[:, 7:8]


@torch.no_grad()
def teacher_features(batch, processor, teacher, device, chunk, grid, persistence=False):
    frames = [f for video in batch['video'] for f in (video[7:8] if persistence else video[8:])]
    features = []
    for start in range(0, len(frames), chunk):
        pixels = processor(images=frames[start:start + chunk], return_tensors='pt')['pixel_values']
        out = teacher(pixel_values=pixels.to(device=device, dtype=next(teacher.parameters()).dtype))
        # DINOv3 ViT sequence: CLS, register tokens, then spatial patches.
        states = out.last_hidden_state.float()
        tokens = [states[:, :1]]
        if grid:
            patches = states[:, 1 + teacher.config.num_register_tokens:]
            side = math.isqrt(patches.shape[1])
            if side * side != patches.shape[1]:
                raise ValueError('Expected square DINOv3 spatial patches after excluding CLS/register tokens')
            local = patches.transpose(1, 2).reshape(len(patches), -1, side, side)
            local = F.adaptive_avg_pool2d(local, (grid, grid)).flatten(2).transpose(1, 2)
            tokens.append(local)
        features.append(torch.cat(tokens, dim=1))
    result = torch.cat(features).reshape(len(batch['video']), 1 if persistence else 8, 1 + grid * grid, -1)
    return result.expand(-1, 8, -1, -1) if persistence else result


def metric_components(pred, target):
    # Return [B, 8, 2 token types, 2 metrics]; weight semantic and spatial equally
    # instead of allowing the number of grid cells to set their relative weight.
    cosine = 1 - F.cosine_similarity(pred.float(), target.float(), dim=-1)
    mse = (pred.float() - target.float()).square().mean(-1)
    components = torch.stack((cosine, mse), -1)
    pooled = components[:, :, :1].mean(2)
    spatial = components[:, :, 1:].mean(2) if pred.shape[2] > 1 else pooled
    return torch.stack((pooled, spatial), dim=2)


def objective(components, args, valid=None):
    combined = components[..., 0] + args.mse_weight * components[..., 1]
    if args.spatial_grid:
        combined = (combined[..., 0] + args.spatial_weight * combined[..., 1]) / (1 + args.spatial_weight)
    else:
        combined = combined[..., 0]
    if valid is not None:
        return (combined * valid).sum() / valid.sum().clamp_min(1)
    return combined.mean()


def valid_future_mask(batch, device):
    indices = torch.tensor(batch['indices'], device=device)
    return (indices[:, 8:] > indices[:, 7:8]).float()


@torch.no_grad()
def evaluate(model, loader, processor, teacher_processor, teacher, accelerator, args, step, output):
    model.eval()
    modes = ['normal', 'video_only', 'caption_only', 'shuffled', 'persistence']
    collected, collected_masks = [], []
    for batch in tqdm(loader, desc='Validation', disable=not accelerator.is_main_process, leave=False):
        target = teacher_features(batch, teacher_processor, teacher, accelerator.device,
                                  args.teacher_chunk_size, args.spatial_grid)
        all_metrics = []
        for mode in modes:
            if mode == 'persistence':
                prediction = teacher_features(batch, teacher_processor, teacher, accelerator.device,
                                              args.teacher_chunk_size, args.spatial_grid, persistence=True)
            else:
                inputs = make_inputs(batch, processor, accelerator.device, args.num_metaqueries, mode=mode)
                with accelerator.autocast():
                    prediction = model(inputs, future_offsets(batch, accelerator.device))
            all_metrics.append(metric_components(prediction, target))
        # Gather per-example metrics so Accelerate can remove padded duplicates.
        collected.append(accelerator.gather_for_metrics(torch.stack(all_metrics, dim=1)).cpu())
        collected_masks.append(accelerator.gather_for_metrics(valid_future_mask(batch, accelerator.device)).cpu())
    valid = torch.cat(collected_masks)
    counts = valid.sum(0)
    metrics = (torch.cat(collected) * valid[:, None, :, None, None]).sum(0) / counts.clamp_min(1)[None, :, None, None]
    report = {'step': step, 'valid_samples_by_horizon': counts.tolist(), 'modes': {}}
    for mode, values in zip(modes, metrics):
        report['modes'][mode] = {
            'loss': objective(values.unsqueeze(0), args, counts.unsqueeze(0)).item(),
            'pooled_cosine_by_horizon': (1 - values[:, 0, 0]).tolist(),
            'pooled_mse_by_horizon': values[:, 0, 1].tolist(),
            'spatial_cosine_by_horizon': (1 - values[:, 1, 0]).tolist(),
            'spatial_mse_by_horizon': values[:, 1, 1].tolist(),
        }
    if accelerator.is_main_process:
        with (output / 'validation.jsonl').open('a') as f:
            f.write(json.dumps(report) + '\n')
        tqdm.write(f"Validation step {step}: " + ' '.join(
            f"{mode}={report['modes'][mode]['loss']:.4f}" for mode in modes))
    model.train()
    return report


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv-path', required=True)
    p.add_argument('--video-dir', required=True)
    p.add_argument('--output-dir', default='outputs/kinetics_future_v3')
    p.add_argument('--qwen-model', default='Qwen/Qwen3-VL-4B-Instruct')
    p.add_argument('--teacher-model', default='facebook/dinov3-vitb16-pretrain-lvd1689m')
    for name, default in [('num-metaqueries', 16), ('width', 768), ('heads', 12),
                          ('batch-size', 1), ('epochs', 10), ('max-steps', 10000),
                          ('gradient-accumulation-steps', 8), ('warmup-steps', 100),
                          ('num-workers', 4), ('teacher-chunk-size', 8),
                          ('save-every', 500), ('eval-every', 500),
                          ('val-max-samples', 256), ('seed', 42), ('spatial-grid', 4)]:
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--frame-interval', type=float, default=.25, help='Seconds between sampled frames')
    p.add_argument('--val-fraction', type=float, default=.05)
    p.add_argument('--caption-dropout', type=float, default=.2)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--vision-learning-rate', type=float, default=1e-5)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--mse-weight', type=float, default=1.)
    p.add_argument('--spatial-weight', type=float, default=1.)
    p.add_argument('--train-vision', action=argparse.BooleanOptionalAction, default=False,
                   help='Compatibility flag. V3 requires the Qwen visual tower to stay frozen.')
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--mixed-precision', choices=['no', 'bf16', 'fp16'], default='bf16')
    p.add_argument('--resume', help="Checkpoint directory, or 'latest' within --output-dir")
    args = p.parse_args()
    for name in ('num_metaqueries', 'width', 'heads', 'batch_size', 'epochs', 'max_steps',
                 'gradient_accumulation_steps', 'teacher_chunk_size', 'save_every', 'eval_every',
                 'val_max_samples'):
        if getattr(args, name) <= 0:
            p.error(name + ' must be positive')
    if args.width % args.heads or not 0 < args.val_fraction < 1:
        p.error('width must be divisible by heads; val-fraction must be between 0 and 1')
    if args.spatial_grid not in (0, 1, 2, 4, 7, 14):
        p.error('spatial-grid must be one of 0, 1, 2, 4, 7, 14; 0 means pooled-only')
    if not 0 <= args.caption_dropout <= 1 or args.num_workers < 0 or args.warmup_steps < 0:
        p.error('Invalid caption dropout, workers, or warmup')
    for name in ('frame_interval', 'learning_rate', 'vision_learning_rate', 'mse_weight', 'spatial_weight'):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name in ('frame_interval', 'learning_rate', 'vision_learning_rate') and value == 0):
            p.error(name + ' has an invalid value')
    if args.train_vision:
        p.error('Qwen is fully frozen in v3. Remove --train-vision or use --no-train-vision.')
    return args


def main():
    args = parse_args()
    args.resume = resolve_resume_path(args.resume, args.output_dir)
    accelerator = Accelerator(mixed_precision=args.mixed_precision,
                              gradient_accumulation_steps=args.gradient_accumulation_steps,
                              dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True))
    set_seed(args.seed)
    dtype = {'no': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.mixed_precision]
    processor = AutoProcessor.from_pretrained(args.qwen_model)
    processor.tokenizer.padding_side = 'left'
    teacher_processor = AutoImageProcessor.from_pretrained(args.teacher_model)
    teacher = AutoModel.from_pretrained(args.teacher_model, torch_dtype=dtype)
    if teacher.config.model_type != 'dinov3_vit':
        raise ValueError('v3 requires a DINOv3 ViT teacher, not ConvNeXt or another architecture')
    teacher.requires_grad_(False).eval().to(accelerator.device)
    model = SpatialFutureModel(args, processor, dtype, teacher.config.hidden_size)
    inventory = KineticsCSVDataset(args.csv_path, args.video_dir, num_frames=16)
    train_samples, val_samples = split_samples(inventory.samples, args.val_fraction, args.seed)
    # Fixed validation subset and deterministic temporal windows across evaluations.
    val_samples = sorted(val_samples, key=lambda s: s['filename'])[:args.val_max_samples]
    train_data = TemporalKinetics(train_samples, args.frame_interval, True)
    val_data = TemporalKinetics(val_samples, args.frame_interval, False)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         collate_fn=collate, pin_memory=True)
    train_loader = DataLoader(train_data, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_data, shuffle=False, **loader_kwargs)
    vision, other = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (vision if name.startswith('backbone.visual.') else other).append(param)
    optimizer = torch.optim.AdamW([
        {'params': other, 'lr': args.learning_rate},
        {'params': vision, 'lr': args.vision_learning_rate}], weight_decay=args.weight_decay)
    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)
    total_steps = min(args.max_steps, args.epochs * math.ceil(len(train_loader) / args.gradient_accumulation_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)
    accelerator.register_for_checkpointing(scheduler)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        processor.save_pretrained(output / 'processor')
        (output / 'config.json').write_text(json.dumps(vars(args), indent=2))
        (output / 'split.json').write_text(json.dumps({
            'train': [s['filename'] for s in train_samples],
            'val': [s['filename'] for s in val_samples]}, indent=2))
    progress = {'step': 0, 'epoch': 0, 'batch': 0}
    if args.resume:
        if not Path(args.resume).is_dir():
            raise FileNotFoundError(
                f'Rank {accelerator.process_index} cannot access checkpoint {args.resume!r}. '
                'The checkpoint must be visible on every training node.')
        accelerator.print(f'Resuming checkpoint: {args.resume}')
        accelerator.load_state(args.resume)
        progress = json.loads((Path(args.resume) / 'progress.json').read_text())

    def save():
        path = output / f"checkpoint-{progress['step']}"
        accelerator.save_state(str(path))
        if accelerator.is_main_process:
            (path / 'progress.json').write_text(json.dumps(progress))
        accelerator.wait_for_everyone()

    accelerator.print(f'Train: {len(train_data)}; validation: {len(val_data)}; updates: {total_steps}; LLM frozen')
    bar = tqdm(total=total_steps, initial=progress['step'], desc='Training', unit='step',
               disable=not accelerator.is_main_process, dynamic_ncols=True)
    model.train()
    for epoch in range(progress['epoch'], args.epochs):
        if progress['step'] >= total_steps:
            break
        train_loader.set_epoch(epoch)
        skip = progress['batch'] if epoch == progress['epoch'] else 0
        epoch_loader = accelerator.skip_first_batches(train_loader, skip) if skip else train_loader
        for batch_index, batch in enumerate(epoch_loader, start=skip):
            with accelerator.accumulate(model):
                inputs = make_inputs(batch, processor, accelerator.device, args.num_metaqueries,
                                     caption_dropout=args.caption_dropout)
                target = teacher_features(batch, teacher_processor, teacher, accelerator.device,
                                          args.teacher_chunk_size, args.spatial_grid)
                with accelerator.autocast():
                    prediction = model(inputs, future_offsets(batch, accelerator.device))
                    components = metric_components(prediction, target)
                    loss = objective(components, args, valid_future_mask(batch, accelerator.device))
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                did_update = accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped
                if did_update:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            progress.update(epoch=epoch, batch=batch_index + 1)
            if did_update:
                progress['step'] += 1
                stats = accelerator.reduce(torch.stack((loss.detach(), components[..., 0].mean().detach(),
                                                        components[..., 1].mean().detach())), reduction='mean').tolist()
                bar.set_postfix(loss=f'{stats[0]:.4f}', cosine=f'{1-stats[1]:.4f}', mse=f'{stats[2]:.4f}', refresh=False)
                bar.update()
                if progress['step'] % args.eval_every == 0:
                    evaluate(model, val_loader, processor, teacher_processor, teacher,
                             accelerator, args, progress['step'], output)
                if progress['step'] % args.save_every == 0:
                    save()
                if progress['step'] >= total_steps:
                    break
        else:
            progress.update(epoch=epoch + 1, batch=0)
    bar.close()
    if progress['step'] % args.eval_every:
        evaluate(model, val_loader, processor, teacher_processor, teacher,
                 accelerator, args, progress['step'], output)
    save()
    accelerator.end_training()


if __name__ == '__main__':
    main()
