"""Materialize the same frozen feature cache on one GPU or disjoint torchrun shards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from face_adapter.data.pairs import read_pairs, digest, sample
from face_adapter.planning import exclusive, save_json, selection, validate_outputs


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--csv', type=Path)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--flash-root', type=Path)
    p.add_argument('--face-root', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--split', choices=['train','val','test'], required=True)
    p.add_argument('--height', type=int, default=768)
    p.add_argument('--width', type=int, default=1344)
    p.add_argument('--num-frames', type=int, default=9)
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--limit', type=int, default=64, help='Global limit before sharding. 0 uses all.')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--view', type=int, default=0)
    p.add_argument('--degradation-config', type=Path, default=Path(__file__).resolve().parent/'configs/degradation.json')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--trust-single', action='store_true')
    p.add_argument('--threshold', type=float, default=.32)
    p.add_argument('--margin', type=float, default=.06)
    p.add_argument('--skip-broken', action='store_true', help='Skip unreadable input media and count failures')
    a = p.parse_args()
    if a.view < 0 or (a.view and a.split != 'train'):
        p.error('Only training supports additional nonnegative views')
    if min(a.height, a.width, a.scale) <= 0 or any(i%16 or i%a.scale for i in [a.height, a.width]):
        p.error('Dimensions must be positive multiples of 16 and the SR scale')
    if a.num_frames < 5 or a.num_frames % 4 != 1:
        p.error('Use 4n+1 frames with n >= 1')
    if not a.preflight and not (a.flash_root and a.face_root):
        p.error('Extraction requires --flash-root and --face-root')
    if not -1 <= a.threshold <= 1 or not 0 <= a.margin <= 2:
        p.error('Invalid identity thresholds')
    return a


def main():
    a = arguments()
    world, rank = int(os.getenv('WORLD_SIZE', 1)), int(os.getenv('RANK', 0))
    if world > 1:
        a.device = 'cuda:' + os.environ['LOCAL_RANK']
    root = a.data_root.resolve()
    csv = a.csv or root/'face_ref_pairs_100k.csv'
    cfg = json.loads(a.degradation_config.read_text())
    rows, summary = read_pairs(root, csv, a.split)
    if world > 1 and not a.preflight:
        # An expanding FVSR tree could otherwise give different index ranges to different workers.
        from torch import distributed as dist
        dist.init_process_group('gloo')
        try:
            snapshot = hashlib.sha256()
            for row in rows:
                snapshot.update(json.dumps([row['identity'], row['key'], list(map(str, row['refs']))]).encode())
            fingerprints = [None]*world
            dist.all_gather_object(fingerprints, snapshot.hexdigest())
            if len(set(fingerprints)) != 1:
                raise RuntimeError('Input list changed across ranks. Stabilize the CSV/media and retry.')
        finally:
            dist.destroy_process_group()
    indices = selection(len(rows), a.offset, a.limit, rank, world)
    directory = a.cache/('qa' if a.preflight else a.split)
    directory.mkdir(parents=True, exist_ok=True)
    summary.update(split=a.split, rank=rank, world=world, selected=len(indices), accepted=0,
                   skipped_ref=0, no_match=0, broken=0, reused=0, valid_frames=0, checked=0)
    if not a.preflight and indices:
        import torch
        from face_adapter import cache
        from face_adapter.flash import Flash, REVISION
        from face_adapter.geometry import Geometry
        from face_adapter.model import tensors
        from face_adapter.surface import support_stats
        settings = dict(format=cache.FORMAT, flash_revision=REVISION, shape=[a.num_frames,a.height,a.width],
                        profile=cfg, seed=a.seed, scale=a.scale, trust_single=a.trust_single,
                        threshold=a.threshold, margin=a.margin,
                        source_csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest())
        validate_outputs(a.cache, settings)
        flash = Flash(a.flash_root, a.device, a.seed)
        geo = Geometry(a.face_root, a.device)
        with exclusive(a.cache/'.metadata.lock'):
            validate_outputs(a.cache, settings)
            signature = cache.write_tail(a.cache, flash.tail)
            save_json(a.cache/'cache.json', settings)
    for idx in indices:
        row = rows[idx]
        key = row['key']
        identity = digest(row['identity'])
        path = directory/f'{identity}_{key}_{a.view}.pt'
        if not a.preflight and path.exists():
            summary['reused'] += 1
            continue
        seed = (a.seed+int(key[:8],16)+a.view*100003) % (2**32)
        try:
            item = sample(row, (a.width,a.height), a.num_frames, cfg, a.scale, seed, a.split=='train')
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            if not a.skip_broken or isinstance(error, FileNotFoundError):
                raise
            print(f'[{rank}] input {idx} skipped: {type(error).__name__}', flush=True)
            summary['broken'] += 1
            continue
        if a.preflight:
            prefix = directory/f'{a.split}_{idx}_v{a.view}'
            for name in ('hq','lq'):
                item[name][0].save(f'{prefix}_{name}.png')
            save_json(f'{prefix}.json', item['degradation'])
            summary['checked'] += 1
            continue
        try:
            ref = geo.reference(item['reference'])
        except ValueError as err:
            print(f'[{rank}] reference {idx} rejected: {err}', flush=True)
            summary['skipped_ref'] += 1
            continue
        trace = flash.run(item['lq'], (a.height,a.width), geo, [ref], capture=True,
                          threshold=a.threshold, margin=a.margin, trust_single=a.trust_single)
        if not trace.cached:
            summary['no_match'] += 1
            continue
        for obs in trace.cached:
            target = item['hq'][obs['t']].crop(obs['box'])
            obs['target'] = torch.from_numpy(np.array(target)).permute(2, 0, 1).contiguous()
        cache.atomic_save(dict(format=cache.FORMAT, identity=identity, signature=signature,
                               ref=tensors(ref['ref']), frames=trace.cached, frame_count=a.num_frames,
                               start=item['start_frame'], degradation=json.dumps(item['degradation'])), path)
        summary['accepted'] += 1
        summary['valid_frames'] += len(trace.cached)
        print(f'[{rank}] input {idx}: {len(trace.cached)}/{a.num_frames} {support_stats(trace.cached)}', flush=True)
    if not a.preflight and indices:
        summary['peak_allocated_mib'] = torch.cuda.max_memory_allocated(a.device)/2**20
    label = 'qa' if a.preflight else 'extract'
    name = f'{label}_{a.split}_v{a.view}_{a.offset}_{a.limit}_w{world}_r{rank}.json'
    save_json(a.cache/'reports'/name, summary)
    print(json.dumps(summary), flush=True)
    if world == 1 and not (summary['accepted']+summary['reused']+summary['checked']):
        raise RuntimeError('No usable clips in this selection')


if __name__ == '__main__':
    main()
