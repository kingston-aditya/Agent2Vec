"""Read the first DOMINO frames, an instruction, and an aligned action chunk.

Run as python -m dataloaders.domino_vla_dataloader --help for a smoke test.
"""
import argparse
import io
import json
import math
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from domino_dataloader import DominoDataset, domino_collate_fn, find_episodes


DEFAULT_ROOT = '/bucket/YamadaU/asarkar/DOMINO/dataset/'
ACTION_KEY = 'joint_action/vector'


def action_candidates(record):
    path_type = PurePosixPath if 'archive_path' in record else Path
    video = path_type(record['video_path'])
    video_dir = next(p for p in video.parents if p.name in ('video', 'videos'))
    data = video_dir.parent / 'data'
    return tuple(dict.fromkeys((data / video.relative_to(video_dir).with_suffix('.hdf5'),
                               data / (video.stem + '.hdf5'))))


def index_action_files(records):
    """Match by episode stem inside the same archive or extracted dataset tree."""
    last_archive, members = None, set()
    result = []
    for record in records:
        candidates = action_candidates(record)
        if 'archive_path' in record:
            path = record['archive_path']
            if path != last_archive:
                with zipfile.ZipFile(path) as archive:
                    members = set(archive.namelist())
                last_archive = path
            match = next((p for p in candidates if str(p) in members), None)
        else:
            match = next((p for p in candidates if p.is_file()), None)
        if match is None:
            raise FileNotFoundError(f'{record["episode_id"]}: missing action HDF5; expected {candidates}')
        result.append(dict(record, action_path=str(match)))
    return result


@contextmanager
def open_action_file(record):
    import h5py

    path = record['action_path']
    if 'archive_path' in record:
        with zipfile.ZipFile(record['archive_path']) as archive:
            payload = archive.read(path)
        with io.BytesIO(payload) as buffer, h5py.File(buffer, 'r') as handle:
            yield handle
    else:
        with h5py.File(path, 'r') as handle:
            yield handle


class DominoVLADataset(DominoDataset):
    """Pair DOMINO video/instruction episodes with explicitly aligned action labels.

    By default, actions come from data/episodeK.hdf5 in the same archive.
    An optional JSONL manifest has one row per selected episode, containing episode_id,
    action_frame, and actions of shape [action_horizon, action_dim]. Frame indices
    start at zero. The first target is the action to execute at action_frame,
    the final observed frame. Subsequent targets follow the robot control clock.
    """

    def __init__(self, root=DEFAULT_ROOT, action_manifest=None, *, num_frames=8, frame_stride=1,
                 action_horizon=1, action_dim=None, action_offset=0, caption_pool='seen',
                 training=True, caption_index=0, size=(224, 224), source='auto',
                 records=None):
        if action_dim is None:
            action_dim = 14 if action_manifest is None else 7
        if min(num_frames, frame_stride, action_horizon, action_dim) < 1:
            raise ValueError('Frame count, frame stride, action horizon and action dimension must be positive')
        self.prefix_indices = list(range(0, num_frames * frame_stride, frame_stride))
        self.action_frame = self.prefix_indices[-1]
        available = find_episodes(root, source) if records is None else records
        self.action_horizon, self.action_dim = action_horizon, action_dim
        self.action_offset = action_offset
        if action_manifest is None:
            selected = index_action_files(available)
            self.targets = None
        else:
            if action_offset:
                raise ValueError('action_offset applies only to native HDF5 targets')
            self.targets = self._read_manifest(action_manifest, available)
            by_id = {record['episode_id']: record for record in available}
            selected = [by_id[key] for key in self.targets]
        super().__init__(num_frames=num_frames, caption_pool=caption_pool,
                         training=training, caption_index=caption_index, size=size,
                         records=selected)

    def _read_manifest(self, action_manifest, available):
        by_id = {record['episode_id']: record for record in available}
        targets = {}
        manifest = Path(action_manifest).expanduser()
        with manifest.open(encoding='utf-8') as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                location = f'{manifest}:{lineno}'
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{location}: invalid JSON: {exc.msg}') from exc
                if not isinstance(row, dict) or not isinstance(row.get('episode_id'), str):
                    raise ValueError(f'{location}: expected an object with a string episode_id')
                episode_id = row['episode_id']
                if episode_id not in by_id:
                    raise ValueError(f'{location}: episode_id not found in DOMINO inventory: {episode_id}')
                if episode_id in targets:
                    raise ValueError(f'{location}: duplicate episode_id: {episode_id}')
                frame = row.get('action_frame')
                if type(frame) is not int or frame != self.action_frame:
                    raise ValueError(f'{location}: action_frame must equal the final observed frame '
                                     f'({self.action_frame}), got {frame!r}')
                actions = row.get('actions')
                if not _valid_actions(actions, self.action_horizon, self.action_dim):
                    raise ValueError(f'{location}: actions must contain finite numbers with shape '
                                     f'[{self.action_horizon}, {self.action_dim}]')
                targets[episode_id] = actions
        if not targets:
            raise ValueError(f'No labeled episodes in {manifest}')
        return targets

    def _native_actions(self, record, num_video_frames):
        episode = record['episode_id']
        with open_action_file(record) as handle:
            if ACTION_KEY not in handle:
                raise KeyError(f'{episode}: /{ACTION_KEY} missing from {record["action_path"]}')
            actions = handle[ACTION_KEY]
            shape = getattr(actions, 'shape', ())
            if len(shape) != 2 or shape[1] != self.action_dim:
                raise ValueError(f'{episode}: expected actions shaped [T, {self.action_dim}], got {shape}')
            if shape[0] != num_video_frames:
                raise ValueError(f'{episode}: {num_video_frames} video frames versus {shape[0]} action rows. '
                                 'Check the export alignment before using this episode.')
            start = self.action_frame + self.action_offset
            end = start + self.action_horizon
            if start < 0 or end > shape[0]:
                raise ValueError(f'{episode}: action rows [{start}:{end}] outside {shape[0]} rows')
            return actions[start:end]

    def _frame_indices(self, total):
        if total <= self.action_frame:
            raise ValueError(f'Video has {total} frames, but frame {self.action_frame} is required')
        return self.prefix_indices.copy()

    def __getitem__(self, index):
        import torch

        sample = super().__getitem__(index)
        if sample['frame_indices'] != self.prefix_indices:
            raise RuntimeError('The base DOMINO loader did not use the requested observation frames. '
                               'Update dataloaders/domino_dataloader.py together with this file.')
        if self.targets is None:
            if 'num_video_frames' not in sample:
                # Older base loaders omit this metadata. Recover the full video
                # length; len(sample['video']) is only the observation count.
                import decord

                record = self.records[index]
                source = record['video_path']
                if 'archive_path' in record:
                    with zipfile.ZipFile(record['archive_path']) as archive:
                        source = io.BytesIO(archive.read(source))
                reader = decord.VideoReader(source, ctx=decord.cpu(0), num_threads=1)
                sample['num_video_frames'] = len(reader)
                del reader
            values = self._native_actions(self.records[index], sample['num_video_frames'])
        else:
            values = self.targets[sample['episode_id']]
        actions = torch.as_tensor(values, dtype=torch.float32)
        if not torch.isfinite(actions).all():
            raise ValueError(f'{sample["episode_id"]}: actions exceed float32 range')
        sample.update(instruction=sample['caption'], actions=actions,
                      action_frame=self.action_frame)
        if self.targets is None:
            sample['action_start_row'] = self.action_frame + self.action_offset
        return sample


def _valid_actions(actions, horizon, dimension):
    return (isinstance(actions, list) and len(actions) == horizon
            and all(isinstance(step, list) and len(step) == dimension
                    and all(type(value) in (int, float) and math.isfinite(value)
                            for value in step)
                    for step in actions))


def domino_vla_collate_fn(batch):
    """Keep PIL clips and instructions as lists, stack actions as [B, H, D]."""
    import torch

    result = domino_collate_fn(batch)
    result['actions'] = torch.stack(result['actions'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=DEFAULT_ROOT)
    parser.add_argument('--action-manifest', help='Optional JSONL override for native HDF5 targets')
    parser.add_argument('--source', choices=['auto', 'zip', 'extracted'], default='auto')
    parser.add_argument('--num-frames', type=int, default=8)
    parser.add_argument('--frame-stride', type=int, default=1)
    parser.add_argument('--action-horizon', type=int, default=1)
    parser.add_argument('--action-dim', type=int, help='Defaults to 14 for DOMINO HDF5 and 7 for a JSONL manifest')
    parser.add_argument('--action-offset', type=int, default=0,
                        help='Offset from final frame index to first action row')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--index-only', action='store_true',
                        help='Check episode file matches without decoding or reading HDF5 arrays')
    args = parser.parse_args()
    dataset = DominoVLADataset(
        args.root, args.action_manifest, source=args.source,
        num_frames=args.num_frames, frame_stride=args.frame_stride,
        action_horizon=args.action_horizon, action_dim=args.action_dim,
        action_offset=args.action_offset,
        training=False)
    print(f'Labeled episodes: {len(dataset)}; observation indices: {dataset.prefix_indices}')
    if args.index_only:
        return

    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        collate_fn=domino_vla_collate_fn)
    batch = next(iter(loader))
    print(f'Action batch: {tuple(batch["actions"].shape)}')
    for episode, instruction in zip(batch['episode_id'], batch['instruction']):
        print(f'{episode}: {instruction}')


if __name__ == '__main__':
    main()
