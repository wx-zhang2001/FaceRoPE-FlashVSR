"""Index all existing clips and write corrected pairing metadata without media changes."""
import argparse
import csv
import json
import os
from pathlib import Path


def write_once(path, content):
    if path.exists():
        raise FileExistsError(f'Refusing to replace {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp_{os.getpid()}')
    temporary.write_text(content, encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    root = args.data_root.resolve()
    source = (args.csv or root / 'face_ref_pairs_100k.csv').resolve()
    by_id = {}
    duplicates = set()
    for path in (root / 'genvideo').rglob('*.mp4'):
        if path.stem in by_id:
            duplicates.add(path.stem)
        else:
            by_id[path.stem] = path.resolve()
    for stem in duplicates:
        by_id.pop(stem, None)
    fields = ['id', 'identity', 'output_video', 'reference_images']
    rows = []
    stats = dict(indexed_videos=len(by_id), duplicate_video_stems=len(duplicates),
                 skipped_missing_video=0, skipped_missing_reference=0,
                 skipped_duplicate_video=0)
    seen = set()
    with source.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not set(fields).issubset(reader.fieldnames or ()):
            parser.error(f'Require CSV fields {fields}')
        for row in reader:
            if args.limit and len(rows) >= args.limit:
                break
            clip_id = row['id'].strip()
            identity = row['identity'].strip()
            if not clip_id or not identity:
                raise ValueError('Empty id or identity')
            direct = (root / row['output_video'].strip()).resolve()
            if not direct.is_relative_to(root):
                raise ValueError('Video path outside dataset root')
            video = direct if direct.is_file() else by_id.get(clip_id)
            if video is None:
                stats['skipped_missing_video'] += 1
                continue
            if video in seen:
                stats['skipped_duplicate_video'] += 1
                continue
            refs = []
            for value in row['reference_images'].split(';'):
                path = (root / value.strip()).resolve()
                if not path.is_relative_to(root):
                    raise ValueError('Reference path outside dataset root')
                if path.is_file():
                    refs.append(path.relative_to(root).as_posix())
            if not refs:
                stats['skipped_missing_reference'] += 1
                continue
            seen.add(video)
            rows.append(dict(id=clip_id, identity=identity,
                             output_video=video.relative_to(root).as_posix(),
                             reference_images=';'.join(refs)))
    import io
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write_once(args.output, buffer.getvalue())
    stats.update(selected=len(rows), source_csv=str(source), output=str(args.output),
                 media_files_created=0)
    summary = args.output.with_suffix('.summary.json')
    write_once(summary, json.dumps(stats, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
