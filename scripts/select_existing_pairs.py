"""Build a small smoke-test manifest from existing media; never create media."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path


def partition(identity):
    code = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % 100
    return 'val' if code < 2 else 'test' if code < 4 else 'train'


def atomic_write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') == content:
            return False
        raise FileExistsError(f'Refusing to replace a different manifest: {path}; use a fresh RUN')
    temporary = path.with_name(path.name + f'.tmp_{os.getpid()}')
    try:
        temporary.write_text(content, encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train', type=int, default=2)
    parser.add_argument('--val', type=int, default=1)
    parser.add_argument('--test', type=int, default=2)
    args = parser.parse_args()
    if args.train < 2 or args.val < 1 or args.test < 2:
        parser.error('Smoke controls need at least 2 train, 1 val and 2 test identities')

    root = args.data_root.resolve()
    source = (args.csv or root / 'face_ref_pairs_100k.csv').resolve()
    if not root.is_dir() or not source.is_file():
        parser.error('Data root or source CSV does not exist')

    by_id = {}
    duplicate_ids = set()
    for path in (root / 'genvideo').rglob('*.mp4'):
        if path.stem in by_id:
            duplicate_ids.add(path.stem)
        else:
            by_id[path.stem] = path.resolve()
    for stem in duplicate_ids:
        by_id.pop(stem, None)

    quotas = {'train': args.train, 'val': args.val, 'test': args.test}
    selected = {name: [] for name in quotas}
    identities = {name: set() for name in quotas}
    seen_videos = set()
    stats = dict(source_csv=str(source), indexed_videos=len(by_id),
                 duplicate_video_ids=len(duplicate_ids), missing_references=0,
                 corrected_video_paths=0)
    with source.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'id', 'identity', 'output_video', 'reference_images'}
        if not required.issubset(reader.fieldnames or ()):
            parser.error(f'Require CSV fields {sorted(required)}')
        fields = reader.fieldnames
        for row in reader:
            if all(len(selected[name]) >= quotas[name] for name in quotas):
                break
            identity = (row['identity'] or '').strip()
            split = partition(identity)
            if len(selected[split]) >= quotas[split] or identity in identities[split]:
                continue
            original_video = (row['output_video'] or '').strip()
            direct = (root / original_video).resolve()
            if not direct.is_relative_to(root):
                raise ValueError(f'Video path outside dataset root: {original_video}')
            video = direct if direct.is_file() else by_id.get((row['id'] or '').strip())
            if video is None or video in seen_videos:
                continue
            references = []
            for value in (row['reference_images'] or '').split(';'):
                value = value.strip()
                if not value:
                    continue
                path = (root / value).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f'Reference path outside dataset root: {value}')
                if path.is_file():
                    references.append(path.relative_to(root).as_posix())
            if not references:
                stats['missing_references'] += 1
                continue
            resolved_video = video.relative_to(root).as_posix()
            stats['corrected_video_paths'] += int(resolved_video != original_video)
            row['output_video'] = resolved_video
            row['reference_images'] = ';'.join(references)
            selected[split].append(row)
            identities[split].add(identity)
            seen_videos.add(video)

    missing = {name: quotas[name] - len(selected[name]) for name in quotas if len(selected[name]) < quotas[name]}
    if missing:
        raise RuntimeError(f'Not enough usable existing clips: {missing}')

    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for split in ('train', 'val', 'test'):
        writer.writerows(selected[split])
    atomic_write_once(args.output, buffer.getvalue())
    stats.update(selected={name: len(selected[name]) for name in quotas},
                 identities={name: sorted(identities[name]) for name in quotas},
                 clips={name: [row['id'] for row in selected[name]] for name in quotas},
                 media_files_created=0)
    summary = args.output.with_suffix('.summary.json')
    atomic_write_once(summary, json.dumps(stats, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
