"""DOMINO episode videos + instruction JSON loader (ZIP or extracted).

Expected layout, possibly repeated under task/robot directories:
  .../video/episode0.mp4
  .../instructions/episode0.json   # {"seen": [...], "unseen": [...]}

Run: python dataloaders/domino_dataloader.py --root /path/to/DOMINO
"""
import argparse
import io
import json
import random
import zipfile
from pathlib import Path, PurePosixPath


def find_zip_episodes(root, archives):
    records, missing = [], []
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            for name in sorted(names):
                video = PurePosixPath(name)
                if video.suffix.lower() != '.mp4' or '__MACOSX' in video.parts:
                    continue
                video_dir = next((p for p in video.parents if p.name in ('video', 'videos')), None)
                if video_dir is None:
                    continue
                relative = video.relative_to(video_dir).with_suffix('.json')
                candidates = [str(video_dir.parent / directory / candidate)
                              for directory in ('instructions', 'instruction')
                              for candidate in (relative, PurePosixPath(video.stem + '.json'))]
                instruction = next((n for n in candidates if n in names), None)
                if instruction is None:
                    missing.append(f'{path}!{name}')
                    continue
                records.append({'archive_path': str(path), 'video_path': name,
                                'instruction_path': instruction,
                                'episode_id': f'{path.relative_to(root)}!{video.with_suffix("")}'})
    if missing:
        raise FileNotFoundError(f'{len(missing)} archived videos lack matching JSON. First: {missing[0]}')
    return records


def find_episodes(root, source='auto'):
    """Match same-stem video/JSON pairs within each extracted archive tree."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset directory does not exist: {root}')
    if source not in ('auto', 'zip', 'extracted'):
        raise ValueError('source must be auto, zip, or extracted')
    archives = sorted(root.rglob('*.zip')) if source != 'extracted' else []
    if source == 'zip' or (source == 'auto' and archives):
        records = find_zip_episodes(root, archives)
        if not records:
            raise ValueError(f'No MP4/JSON pairs found in {len(archives)} archives under {root}')
        print(f'DOMINO: indexed {len(records)} episodes from {len(archives)} ZIP archives')
        return records
    records, missing = [], []
    for video in sorted(root.rglob('*.mp4')):
        # Permit camera subdirectories below video/, preserving their relative
        # path first, then try a shared per-episode instruction at the root.
        video_dir = next((p for p in video.parents if p.name in ('video', 'videos')), None)
        if video_dir is None or not video_dir.is_relative_to(root):
            continue
        relative = video.relative_to(video_dir).with_suffix('.json')
        candidates = [video_dir.parent / directory / candidate
                      for directory in ('instructions', 'instruction')
                      for candidate in (relative, Path(video.stem + '.json'))]
        instruction = next((p for p in candidates if p.is_file()), None)
        if instruction is None:
            missing.append(str(video))
            continue
        records.append({'video_path': str(video), 'instruction_path': str(instruction),
                        'episode_id': str(video.relative_to(root).with_suffix(''))})
    if missing:
        raise FileNotFoundError(f'{len(missing)} videos have no matching instruction JSON. '
                                f'First example: {missing[0]}. Expected matching episode filenames.')
    if not records:
        raise ValueError(f'No episode MP4/JSON pairs found below {root}. Extract ZIP archives first.')
    return records


def read_captions(path, pool, archive=None):
    if archive is not None:
        data = json.loads(archive.read(path))
    else:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
    captions = data.get(pool)
    if not isinstance(captions, list) or not captions or not all(
            isinstance(c, str) and c.strip() for c in captions):
        raise ValueError(f'{path}: expected a nonempty list of caption strings under {pool!r}')
    return captions


def sample_indices(total, count, stride=None, training=True):
    if total < 1 or count < 1:
        raise ValueError('Video and requested frame count must be positive')
    if stride is None:
        # Uniform sampling across the episode; repeat indices for short videos.
        return [i * total // count for i in range(count)]
    if stride < 1:
        raise ValueError('stride must be positive')
    max_start = max(0, total - 1 - (count - 1) * stride)
    start = random.randint(0, max_start) if training else max_start // 2
    return [min(start + i * stride, total - 1) for i in range(count)]


class DominoDataset:
    """Map-style dataset for torch DataLoader/Accelerate.

    No video data or caption pools are retained in RAM between samples.
    training=True randomly selects a caption from caption_pool; evaluation uses
    caption_index for deterministic language. Split records by trajectory before
    constructing training/evaluation datasets to avoid video leakage.
    """
    def __init__(self, root=None, num_frames=16, caption_pool='seen', training=True,
                 caption_index=0, stride=None, size=(224, 224), records=None, source='auto'):
        if caption_pool not in ('seen', 'unseen'):
            raise ValueError('caption_pool must be seen or unseen')
        if num_frames < 1 or caption_index < 0 or (stride is not None and stride < 1):
            raise ValueError('Invalid frame count, caption index, or stride')
        self.records = list(records) if records is not None else find_episodes(root, source)
        if not self.records:
            raise ValueError('No episode records supplied')
        self.num_frames, self.caption_pool = num_frames, caption_pool
        self.training, self.caption_index = training, caption_index
        self.stride, self.size = stride, size

    def __len__(self):
        return len(self.records)

    def _frame_indices(self, total):
        return sample_indices(total, self.num_frames, self.stride, self.training)

    def __getitem__(self, index):
        import decord
        from PIL import Image
        record = self.records[index]
        video_source = record['video_path']
        if 'archive_path' in record:
            # Read only this episode, not the entire archive. Handles are opened
            # per sample, so workers never share inherited ZIP file handles.
            with zipfile.ZipFile(record['archive_path']) as archive:
                captions = read_captions(record['instruction_path'], self.caption_pool, archive)
                video_source = io.BytesIO(archive.read(record['video_path']))
        else:
            captions = read_captions(record['instruction_path'], self.caption_pool)
        if self.training:
            caption = random.choice(captions)
        else:
            if self.caption_index >= len(captions):
                raise IndexError(f'caption_index exceeds pool length in {record["instruction_path"]}')
            caption = captions[self.caption_index]
        kwargs = dict(ctx=decord.cpu(0), num_threads=1)
        if self.size:
            kwargs.update(width=self.size[0], height=self.size[1])
        try:
            reader = decord.VideoReader(video_source, **kwargs)
            num_video_frames = len(reader)
            indices = self._frame_indices(num_video_frames)
            frames = reader.get_batch(indices).asnumpy()
            if len(frames) != self.num_frames:
                raise ValueError(f'Decoder returned {len(frames)} frames, expected {self.num_frames}')
            fps = float(reader.get_avg_fps())
        except Exception as exc:
            raise RuntimeError(f'Could not load episode {record["video_path"]}: {exc}') from exc
        images = [Image.fromarray(frame).convert('RGB') for frame in frames]
        return {'video': images, 'caption': caption, 'label_str': caption,
                'filename': record['episode_id'], 'episode_id': record['episode_id'],
                'video_path': record['video_path'], 'frame_indices': indices, 'fps': fps,
                'num_video_frames': num_video_frames,
                'caption_pool': self.caption_pool}


def domino_collate_fn(batch):
    # Preserve PIL image lists for Qwen and SigLIP processors.
    return {key: [item[key] for item in batch] for key in batch[0]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--source', choices=['auto', 'zip', 'extracted'], default='auto')
    parser.add_argument('--index-only', action='store_true', help='Count episodes without decoding videos')
    parser.add_argument('--caption-pool', choices=['seen', 'unseen'], default='seen')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=0)
    args = parser.parse_args()
    dataset = DominoDataset(args.root, caption_pool=args.caption_pool, source=args.source)
    print(f'Episodes: {len(dataset)}', flush=True)
    if args.index_only:
        raise SystemExit(0)
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=True, collate_fn=domino_collate_fn)
    batch = next(iter(loader))
    print(f'Episodes: {len(dataset)}')
    for episode, frames, caption in zip(batch['episode_id'], batch['video'], batch['caption']):
        print(f'{episode}: {len(frames)} frames; caption={caption}')
