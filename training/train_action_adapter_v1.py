"""Train an action MLP on frozen v1 VLM/register/causal-encoder features.

See train_action_adapter_v1.md. Uses the same action JSONL format and CLI as
train_action_adapter.py, but loads the original v1 architecture and prompt.
"""
import random
from types import SimpleNamespace

import torch

from train_kinetics_future import FutureModel, make_inputs
from train_action_adapter import (
    ActionDataset, collate, load_frozen_weights, main as train_adapter,
)
from dataloaders.domino_dataloader import find_episodes
from dataloaders.domino_vla_dataloader import (
    DEFAULT_ROOT, DominoVLADataset, action_candidates, domino_vla_collate_fn,
)


class V1FeatureModel(FutureModel):
    """Return the original v1 encoder memory, without running its decoder."""
    def forward(self, inputs):
        mask = inputs['input_ids'].eq(self.token_id)
        if not torch.all(mask.sum(-1) == self.num_queries):
            raise ValueError('Each prompt must contain exactly num_metaqueries reserved tokens')
        states = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        registers = states[mask].reshape(states.shape[0], self.num_queries, -1)
        memory = self.head.project(registers.float()) + self.head.query_positions
        return self.head.encoder(
            memory, mask=self.head.causal_mask(memory.shape[1], memory.device))


def load_encoder(checkpoint, processor, config, dtype, device):
    if 'finetune_qwen' not in config or 'target_dim' not in config:
        raise ValueError('Expected an original v1 run config (finetune_qwen and target_dim required)')
    # Whether Qwen was tuned in pretraining has no effect on downstream freezing:
    # all its trained checkpoint weights are restored, then frozen.
    frozen_config = dict(config, finetune_qwen=False, gradient_checkpointing=False)
    model = V1FeatureModel(SimpleNamespace(**frozen_config), processor, dtype)
    for name in ('decoder', 'output', 'feedback', 'bos', 'future_positions'):
        delattr(model.head, name)
    return load_frozen_weights(model, checkpoint, device)


@torch.no_grad()
def extract(model, processor, batch, device, queries):
    # Reuse the actual v1 prompt builder, including its original fps=1 metadata.
    # Its API expects 16 frames but only supplies the first 8 to Qwen. Fill the
    # unused half with observed frames; never decode or access future images.
    if any(len(frames) != 8 for frames in batch['video']):
        raise ValueError('V1 action adaptation requires exactly eight observed frames')
    observed = {'video': [list(frames) + [frames[-1]] * 8 for frames in batch['video']],
                'label_str': batch['caption']}
    inputs = make_inputs(observed, processor, device, queries)
    return model(inputs).float()


def configure_parser(parser):
    parser.add_argument('--dataset', choices=['manifest', 'domino'], default='manifest')
    parser.add_argument('--domino-root', default=DEFAULT_ROOT)
    parser.add_argument('--domino-source', choices=['auto', 'zip', 'extracted'], default='auto')
    parser.add_argument('--frame-stride', type=int, default=1)
    parser.add_argument('--action-offset', type=int, default=0)
    parser.add_argument('--caption-pool', choices=['seen', 'unseen'], default='seen')
    parser.add_argument('--val-fraction', type=float, default=.05)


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


def domino_adapter_collate(batch):
    result = domino_vla_collate_fn(batch)
    result['state'] = torch.empty((len(batch), 0), dtype=torch.float32)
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
    return train, val, domino_adapter_collate


if __name__ == '__main__':
    train_adapter(encoder_loader=load_encoder, feature_extractor=extract, version='v1',
                  configure_parser=configure_parser, dataset_factory=build_datasets)
