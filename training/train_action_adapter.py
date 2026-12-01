"""Frozen v2/v3 register-encoder features -> three-layer action MLP.

See train_action_adapter.md for the JSONL demonstration format and launch command.
"""
import argparse
import json
import math
import random
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import decord
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from accelerate.utils import set_seed
from transformers import AutoProcessor

from train_kinetics_future_v3 import SpatialFutureModel, make_inputs, collate, resolve_resume_path
from dataloaders.domino_dataloader import find_episodes
from dataloaders.domino_vla_dataloader import (
    DEFAULT_ROOT, DominoVLADataset, action_candidates, domino_vla_collate_fn,
)


class ActionDataset(Dataset):
    def __init__(self, manifest, horizon, action_dim, state_dim):
        self.path = Path(manifest).resolve()
        self.rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        if not self.rows:
            raise ValueError(f'Empty manifest: {manifest}')
        self.horizon, self.action_dim, self.state_dim = horizon, action_dim, state_dim
        for row in self.rows:
            indices = row['context_indices']
            if (len(indices) != 8 or any(type(i) is not int or i < 0 for i in indices)
                    or indices != sorted(indices) or indices[-1] != row['action_frame']):
                raise ValueError('context_indices must be 8 ordered nonnegative indices ending at action_frame')
            if not isinstance(row['instruction'], str):
                raise ValueError('instruction must be text')
            actions = np.asarray(row['actions'], dtype=np.float32)
            if actions.shape != (horizon, action_dim) or not np.isfinite(actions).all():
                raise ValueError(f'actions must be finite [{horizon}, {action_dim}]')
            state = np.asarray(row.get('state', []), dtype=np.float32)
            if state.shape != (state_dim,) or not np.isfinite(state).all():
                raise ValueError(f'state must be finite [{state_dim}]')

    @property
    def episodes(self):
        # Requiring explicit episode IDs prevents overlapping windows crossing splits.
        return {str(row['episode_id']) for row in self.rows}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row['video'])
        if not path.is_absolute():
            path = self.path.parent / path
        reader = decord.VideoReader(str(path), ctx=decord.cpu(0), width=224, height=224, num_threads=1)
        ids = row['context_indices']
        fps = float(reader.get_avg_fps())
        if ids[-1] >= len(reader) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'Invalid video metadata or frame indices: {path}')
        frames = [Image.fromarray(frame) for frame in reader.get_batch(ids).asnumpy()]
        # Preserve the pretraining prompt template, but never read future images.
        times = [(i - ids[0]) / fps for i in ids]
        interval = float(row.get('prediction_interval', .25))
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError('prediction_interval must be positive')
        return dict(video=frames, caption=row['instruction'], fps=fps,
                    indices=[i - ids[0] for i in ids],
                    times=times + [times[-1] + interval * (i + 1) for i in range(8)],
                    actions=row['actions'], state=row.get('state', []))


class ActionMLP(nn.Module):
    def __init__(self, width, queries, hidden, horizon, action_dim, state_dim, pooling):
        super().__init__()
        self.pooling, self.horizon, self.action_dim = pooling, horizon, action_dim
        size = width * (queries if pooling == 'flatten' else 1) + state_dim
        self.net = nn.Sequential(nn.Linear(size, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, horizon * action_dim))

    def forward(self, features, state):
        features = features.flatten(1) if self.pooling == 'flatten' else features.mean(1)
        return self.net(torch.cat([features.float(), state.float()], -1)).reshape(
            -1, self.horizon, self.action_dim)


def load_encoder(checkpoint, processor, config, dtype, device):
    # v2/v3 share the same student architecture. The discarded future decoder's
    # teacher dimension is irrelevant; do not download a SigLIP/DINO teacher.
    config = dict(config, train_vision=False, gradient_checkpointing=False)
    model = SpatialFutureModel(SimpleNamespace(**config), processor, dtype, target_dim=1)
    del model.head.decoder, model.head.output, model.head.time_embed, model.head.horizon_queries
    return load_frozen_weights(model, checkpoint, device)


def load_frozen_weights(model, checkpoint, device):
    """Load every retained feature weight; ignore discarded decoder weights."""
    wanted = set(model.state_dict())
    loaded = set()
    root = Path(checkpoint)
    files = sorted(root.glob('model*.safetensors')) or sorted(root.glob('pytorch_model*.bin'))
    if not files:
        raise FileNotFoundError('Expected Accelerate model.safetensors or pytorch_model.bin (unsharded or shards)')
    for file in files:
        if file.suffix == '.safetensors':
            from safetensors import safe_open
            with safe_open(str(file), framework='pt', device='cpu') as handle:
                state = {key: handle.get_tensor(key) for key in wanted.intersection(handle.keys())}
        else:
            raw = torch.load(file, map_location='cpu', weights_only=True, mmap=True)
            state = {key: value for key, value in raw.items() if key in wanted}
        model.load_state_dict(state, strict=False)
        loaded.update(state)
    if wanted - loaded:
        raise ValueError(f'Checkpoint missing encoder weights: {sorted(wanted - loaded)[:12]}')
    model.requires_grad_(False)
    # SpatialFutureModel.train() intentionally reactivates language training during
    # pretraining. Never call it here: explicitly set all modules to evaluation.
    nn.Module.train(model, False)
    model.to(device)
    assert not any(p.requires_grad for p in model.parameters())
    return model


@torch.no_grad()
def extract(model, processor, batch, device, queries):
    inputs = make_inputs(batch, processor, device, queries, caption_dropout=0.)
    return model(inputs, None, return_features=True).float()


@torch.no_grad()
def evaluate(adapter, encoder, processor, loader, accelerator, args, feature_extractor=extract):
    adapter.eval()
    errors = []
    for batch in loader:
        features = feature_extractor(encoder, processor, batch, accelerator.device, args.queries)
        state = torch.as_tensor(batch['state'], device=accelerator.device, dtype=torch.float32)
        target = torch.as_tensor(batch['actions'], device=accelerator.device, dtype=torch.float32)
        with accelerator.autocast():
            prediction = adapter(features, state)
        per_sample = (prediction.float() - target).square().mean((1, 2))
        errors.append(accelerator.gather_for_metrics(per_sample).cpu())
    adapter.train()
    return torch.cat(errors).mean().item()


def configure_parser(parser):
    parser.add_argument('--dataset', choices=['manifest', 'domino'], default='manifest')
    parser.add_argument('--domino-root', default=DEFAULT_ROOT)
    parser.add_argument('--domino-source', choices=['auto', 'zip', 'extracted'], default='auto')
    parser.add_argument('--frame-stride', type=int, default=1)
    parser.add_argument('--action-offset', type=int, default=0)
    parser.add_argument('--caption-pool', choices=['seen', 'unseen'], default='seen')
    parser.add_argument('--val-fraction', type=float, default=.05)
    parser.add_argument('--prediction-interval', type=float,
                        help='Future prompt interval in seconds; defaults to the pretrained frame interval')


def split_domino_records(records, fraction, seed):
    # Group all cameras of an episode by the shared data/episodeK.hdf5 path.
    groups = {}
    for record in records:
        key = (record.get('archive_path', ''), str(action_candidates(record)[-1]))
        groups.setdefault(key, []).append(record)
    if len(groups) < 2:
        raise ValueError('DOMINO training requires at least two distinct episodes')
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    count = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
    heldout = set(keys[:count])
    train, val = [], []
    for key, episodes in groups.items():
        (val if key in heldout else train).extend(episodes)
    return train, val


def domino_adapter_collate(batch, prediction_interval=.25):
    result = domino_vla_collate_fn(batch)
    result['state'] = torch.empty((len(batch), 0), dtype=torch.float32)
    result['indices'] = result['frame_indices']
    times = []
    for indices, fps in zip(result['frame_indices'], result['fps']):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('DOMINO video FPS must be finite and positive')
        observed = [(index - indices[0]) / fps for index in indices]
        times.append(observed + [observed[-1] + prediction_interval * (step + 1)
                                 for step in range(8)])
    result['times'] = times
    return result


def build_datasets(args):
    if args.dataset == 'manifest':
        if not args.train_manifest or not args.val_manifest:
            raise ValueError('Manifest training requires --train-manifest and --val-manifest')
        train = ActionDataset(args.train_manifest, args.action_horizon, args.action_dim, args.state_dim)
        val = ActionDataset(args.val_manifest, args.action_horizon, args.action_dim, args.state_dim)
        if train.episodes & val.episodes:
            raise ValueError('Training/validation episode IDs overlap')
        return train, val, collate
    if args.train_manifest or args.val_manifest:
        raise ValueError('Select either DOMINO native files or manifest training')
    if args.state_dim:
        raise ValueError('DOMINO currently provides visual observations and actions; use --state-dim 0')
    if not 0 < args.val_fraction < 1:
        raise ValueError('val-fraction must be between zero and one')
    if args.frame_stride < 1:
        raise ValueError('frame-stride must be positive')
    records = find_episodes(args.domino_root, args.domino_source)
    train_records, val_records = split_domino_records(records, args.val_fraction, args.seed)
    kwargs = dict(root=args.domino_root, num_frames=8, frame_stride=args.frame_stride,
                  action_horizon=args.action_horizon, action_dim=args.action_dim,
                  action_offset=args.action_offset, caption_pool=args.caption_pool)
    train = DominoVLADataset(records=train_records, training=True, **kwargs)
    val = DominoVLADataset(records=val_records, training=False, **kwargs)
    return train, val, partial(domino_adapter_collate, prediction_interval=args.prediction_interval)



def main(encoder_loader=load_encoder, feature_extractor=extract, version="v2/v3",
         configure_parser=configure_parser, dataset_factory=build_datasets):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder-checkpoint', required=True, help=f'{version} completed checkpoint or run directory')
    p.add_argument('--train-manifest')
    p.add_argument('--val-manifest')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--action-dim', type=int)
    p.add_argument('--action-horizon', type=int, default=1)
    p.add_argument('--state-dim', type=int, default=0)
    p.add_argument('--pooling', choices=['flatten', 'mean'], default='flatten')
    p.add_argument('--hidden-dim', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--mixed-precision', choices=['no', 'bf16', 'fp16'], default='bf16')
    p.add_argument('--seed', type=int, default=42)
    if configure_parser is not None:
        configure_parser(p)
    args = p.parse_args()
    if dataset_factory is None and not (args.train_manifest and args.val_manifest and args.action_dim):
        p.error("--train-manifest, --val-manifest and --action-dim are required")
    if args.action_dim is None:
        if getattr(args, "dataset", None) == "domino":
            args.action_dim = 14
        else:
            p.error("--action-dim is required")
    if any(getattr(args, name) <= 0 for name in ('action_dim', 'action_horizon', 'hidden_dim', 'batch_size', 'epochs')):
        p.error('Dimensions, batch-size and epochs must be positive')
    if args.state_dim < 0 or args.num_workers < 0 or args.learning_rate <= 0 or args.weight_decay < 0:
        p.error('Invalid state-dim, num-workers, learning-rate or weight-decay')
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    set_seed(args.seed)
    checkpoint = Path(resolve_resume_path(args.encoder_checkpoint, args.output_dir))
    config = json.loads((checkpoint.parent / 'config.json').read_text())
    if getattr(args, 'prediction_interval', None) is None:
        args.prediction_interval = float(config.get('frame_interval', .25))
    if not math.isfinite(args.prediction_interval) or args.prediction_interval <= 0:
        p.error('--prediction-interval must be finite and positive')
    args.encoder_version = version
    args.queries = config['num_metaqueries']
    args.encoder_checkpoint = str(checkpoint)
    output = Path(args.output_dir).resolve()
    if output == checkpoint.parent.resolve() or output == checkpoint.resolve():
        p.error('Use a separate output directory for the action adapter')
    processor_path = checkpoint.parent / 'processor'
    if not processor_path.is_dir():
        raise FileNotFoundError(f'Pretraining processor missing: {processor_path}')
    if dataset_factory is None:
        train = ActionDataset(args.train_manifest, args.action_horizon, args.action_dim, args.state_dim)
        val = ActionDataset(args.val_manifest, args.action_horizon, args.action_dim, args.state_dim)
        if train.episodes & val.episodes:
            raise ValueError('Training/validation episode IDs overlap; split complete demonstrations')
        batch_collator = collate
    else:
        train, val, batch_collator = dataset_factory(args)
    kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=batch_collator,
                  pin_memory=True)
    train_loader = DataLoader(train, shuffle=True, **kwargs)
    val_loader = DataLoader(val, shuffle=False, **kwargs)
    accelerator.print(f'Training samples: {len(train)}; validation samples: {len(val)}')
    processor = AutoProcessor.from_pretrained(str(processor_path))
    processor.tokenizer.padding_side = 'left'
    dtype = {'no': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.mixed_precision]
    encoder = encoder_loader(checkpoint, processor, config, dtype, accelerator.device)
    adapter = ActionMLP(config['width'], args.queries, args.hidden_dim, args.action_horizon,
                        args.action_dim, args.state_dim, args.pooling)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    adapter, optimizer, train_loader, val_loader = accelerator.prepare(
        adapter, optimizer, train_loader, val_loader)
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'config.json').write_text(json.dumps(dict(vars(args), encoder_config=config), indent=2))
        if getattr(args, 'dataset', None) == 'domino':
            (output / 'split.json').write_text(json.dumps({
                'train': [record['episode_id'] for record in train.records],
                'val': [record['episode_id'] for record in val.records]}, indent=2))
    accelerator.wait_for_everyone()
    best = float('inf')
    for epoch in range(args.epochs):
        adapter.train()
        for batch in train_loader:
            features = feature_extractor(encoder, processor, batch, accelerator.device, args.queries)
            state = torch.as_tensor(batch['state'], device=accelerator.device, dtype=torch.float32)
            target = torch.as_tensor(batch['actions'], device=accelerator.device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with accelerator.autocast():
                prediction = adapter(features, state)
                loss = (prediction.float() - target).square().mean()
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(adapter.parameters(), 1.)
            optimizer.step()
        mse = evaluate(adapter, encoder, processor, val_loader, accelerator, args, feature_extractor)
        accelerator.print(f'Epoch {epoch + 1}: validation action MSE={mse:.6f}')
        weights = accelerator.get_state_dict(adapter)
        if accelerator.is_main_process:
            payload = dict(adapter=weights, optimizer=optimizer.state_dict(), epoch=epoch + 1,
                           validation_mse=mse, config=vars(args), encoder_config=config)
            torch.save(payload, output / 'last.pt')
            if mse < best:
                torch.save(payload, output / 'best.pt')
            with (output / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(epoch=epoch + 1, validation_mse=mse)) + '\n')
        best = min(best, mse)
        accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == '__main__':
    main()
