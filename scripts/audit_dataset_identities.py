"""Audit metadata identity isolation on existing data; create no media files."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from face_adapter.data.pairs import partition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selected-id')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh report path')
    root = args.data_root.resolve()
    csv_path = args.csv.resolve()
    by_id, duplicate_stems = {}, set()
    for path in (root / 'genvideo').rglob('*.mp4'):
        if path.stem in by_id:
            duplicate_stems.add(path.stem)
        else:
            by_id[path.stem] = path.resolve()
    for stem in duplicate_stems:
        by_id.pop(stem, None)

    split_clips = Counter()
    split_identities = {name: set() for name in ('train', 'val', 'test')}
    video_owners, reference_owners = {}, {}
    conflicts = dict(video_identity=[], reference_identity=[])
    seen_available = set()
    stats = Counter()
    selected = None

    def resolve(value):
        path = (root / value.strip()).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Path outside dataset root: {value}')
        return path

    with csv_path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'id', 'identity', 'output_video', 'reference_images'}
        if not required.issubset(reader.fieldnames or ()):
            parser.error(f'Require CSV fields {sorted(required)}')
        for line, row in enumerate(reader, 2):
            stats['csv_rows'] += 1
            if any(not (row.get(key) or '').strip() for key in required):
                conflicts.setdefault('empty_required_fields', []).append(line)
                continue
            clip_id = row['id'].strip()
            identity = row['identity'].strip()
            owner = video_owners.setdefault(clip_id, identity)
            if owner != identity and len(conflicts['video_identity']) < 50:
                conflicts['video_identity'].append(dict(id=clip_id, identities=[owner, identity]))
            direct = resolve(row['output_video'])
            video = direct if direct.is_file() else by_id.get(clip_id)
            refs = [resolve(value) for value in row['reference_images'].split(';') if value.strip()]
            for ref in refs:
                key = ref.relative_to(root).as_posix()
                owner = reference_owners.setdefault(key, identity)
                if owner != identity and len(conflicts['reference_identity']) < 50:
                    conflicts['reference_identity'].append(dict(path=key, identities=[owner, identity]))
            if video is None:
                stats['rows_without_existing_video'] += 1
                continue
            stats['rows_with_existing_video'] += 1
            if clip_id in seen_available:
                stats['duplicate_available_video_rows'] += 1
            seen_available.add(clip_id)
            existing_refs = [ref for ref in refs if ref.is_file()]
            stats['missing_reference_files'] += len(refs) - len(existing_refs)
            if not existing_refs:
                stats['available_videos_without_reference'] += 1
                continue
            split = partition(identity)
            split_clips[split] += 1
            split_identities[split].add(identity)
            if args.selected_id and clip_id == args.selected_id:
                selected = dict(id=clip_id, identity=identity, split=split,
                                video=str(video), references=[str(ref) for ref in existing_refs])

    overlaps = {}
    for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        common = sorted(split_identities[left] & split_identities[right])
        overlaps[f'{left}_{right}'] = common
        stats['identity_overlap_count'] += len(common)
    stats['identity_conflicts'] = sum(len(value) for key, value in conflicts.items()
                                      if key in ('video_identity', 'reference_identity'))
    stats['duplicate_video_stems'] = len(duplicate_stems)
    failed = bool(stats['identity_overlap_count'] or stats['identity_conflicts'] or
                  stats['duplicate_video_stems'] or stats['duplicate_available_video_rows'] or
                  stats['available_videos_without_reference'] or conflicts.get('empty_required_fields'))
    report = dict(
        status='failed' if failed else 'passed', data_root=str(root), csv=str(csv_path),
        media_files_created=0, statistics=dict(stats),
        splits={name: dict(clips=split_clips[name], identities=len(split_identities[name]))
                for name in ('train', 'val', 'test')},
        pairwise_identity_overlaps=overlaps, conflicts=conflicts,
        duplicate_video_stems=sorted(duplicate_stems), selected=selected,
        scope='Metadata identity audit only; visual same-person verification is not included.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f'.tmp_{os.getpid()}')
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, args.output)
    print(json.dumps({key: report[key] for key in (
        'status', 'statistics', 'splits', 'pairwise_identity_overlaps', 'selected')},
        indent=2, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
