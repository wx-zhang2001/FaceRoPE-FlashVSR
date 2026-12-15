"""Train the adapter online from existing media without a full feature cache."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from face_adapter import cache
from face_adapter.data.pairs import digest, read_pairs, sample
from face_adapter.flash import Flash, REVISION, fingerprint
from face_adapter.geometry import Geometry
from face_adapter.model import FaceAdapter, tensors
from face_adapter.objective import clip_objective
from face_adapter.planning import Schedule


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--flash-root', type=Path, required=True)
    p.add_argument('--face-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backend', choices=['nccl', 'gloo'], default='nccl')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--height', type=int, default=768)
    p.add_argument('--width', type=int, default=1344)
    p.add_argument('--num-frames', type=int, default=9)
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--degradation-config', type=Path,
                   default=Path(__file__).resolve().parent/'configs/degradation.json')
    p.add_argument('--threshold', type=float, default=.32)
    p.add_argument('--margin', type=float, default=.06)
    p.add_argument('--trust-single', action='store_true')
    p.add_argument('--skip-broken', action='store_true')
    p.add_argument('--max-skips', type=int, default=32)
    p.add_argument('--max-steps', type=int, default=5000)
    p.add_argument('--save-every', type=int, default=250)
    p.add_argument('--val-every', type=int, default=250)
    p.add_argument('--val-count', type=int, default=12)
    p.add_argument('--grad-accum', type=int, default=1)
    p.add_argument('--frames-per-step', type=int, default=3)
    p.add_argument('--negative-prob', type=float, default=.1)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--lr', type=float, default=.0003)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--no-rope', action='store_true')
    p.add_argument('--no-gain', action='store_true')
    p.add_argument('--unconstrained', action='store_true')
    p.add_argument('--temporal', type=float, default=.20)
    p.add_argument('--lpips', action='store_true')
    a = p.parse_args()
    if (a.val_every < 0 or not 0 < a.lr < 1 or not 0 <= a.temporal < 1 or
        min(a.frames_per_step, a.grad_accum, a.rank, a.max_steps,
            a.save_every, a.val_count, a.max_skips) < 1 or
        not 0 <= a.negative_prob <= 1 or a.offset < 0 or a.limit < 0):
        p.error('Invalid training options')
    if min(a.height, a.width, a.scale) <= 0 or any(i % 16 or i % a.scale for i in (a.height, a.width)):
        p.error('Dimensions must be positive multiples of 16 and scale')
    if a.num_frames < 5 or a.num_frames % 4 != 1:
        p.error('Use 4n+1 frames with n >= 1')
    if not -1 <= a.threshold <= 1 or not 0 <= a.margin <= 2:
        p.error('Invalid identity thresholds')
    return a


def subset(rows, offset, limit):
    stop = min(len(rows), offset+limit) if limit else len(rows)
    if stop <= offset:
        raise ValueError('No candidates in requested range')
    return rows[offset:stop]


def rows_inventory(train_rows, val_rows):
    value = hashlib.sha256()
    for row in train_rows + val_rows:
        value.update(json.dumps([row['identity'], row['key'], list(map(str, row['refs']))]).encode())
    return value.hexdigest()


class OnlineExtractor:
    def __init__(self, args, device, signature):
        self.args = args
        self.device = device
        self.signature = signature
        self.flash = Flash(args.flash_root, device, args.seed)
        self.geo = Geometry(args.face_root, device)
        self.profile = json.loads(args.degradation_config.read_text())

    def metadata(self, csv_path):
        a = self.args
        return dict(format=cache.FORMAT, mode='online', flash_revision=REVISION,
                    shape=[a.num_frames, a.height, a.width], profile=self.profile,
                    seed=a.seed, scale=a.scale, trust_single=a.trust_single,
                    threshold=a.threshold, margin=a.margin,
                    source_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest())

    def extract(self, row, view, training):
        a = self.args
        seed = (a.seed + int(row['key'][:8], 16) + view*100003) % (2**32)
        try:
            item = sample(row, (a.width, a.height), a.num_frames, self.profile,
                          a.scale, seed, training)
            ref = self.geo.reference(item['reference'])
            trace = self.flash.run(item['lq'], (a.height, a.width), self.geo, [ref],
                                   capture=True, threshold=a.threshold, margin=a.margin,
                                   trust_single=a.trust_single)
        except (ValueError, OSError, subprocess.CalledProcessError):
            if a.skip_broken:
                return None
            raise
        if not trace.cached:
            return None
        for obs in trace.cached:
            target = item['hq'][obs['t']].crop(obs['box'])
            obs['target'] = torch.from_numpy(np.array(target)).permute(2, 0, 1).contiguous()
        return dict(format=cache.FORMAT, identity=digest(row['identity']),
                    signature=self.signature, ref=tensors(ref['ref']), frames=trace.cached,
                    frame_count=a.num_frames, start=item['start_frame'],
                    degradation=json.dumps(item['degradation']))

    def negative(self, value, rows, start):
        for offset in range(len(rows)):
            row = rows[(start+offset) % len(rows)]
            if digest(row['identity']) == value['identity']:
                continue
            with Image.open(row['refs'][0]) as image:
                reference = ImageOps.exif_transpose(image).convert('RGB')
            try:
                other = self.geo.reference(reference)
            except ValueError:
                if self.args.skip_broken:
                    continue
                raise
            replacement = dict(identity=digest(row['identity']), ref=tensors(other['ref']))
            return cache.wrong_reference(value, replacement)
        raise ValueError('Wrong-reference controls require at least two identities')



def train(a, dev, world, rank):
    torch.manual_seed(a.seed)
    root = a.data_root.resolve()
    csv_path = a.csv.resolve()
    print(f'[{rank}] Reading online input manifest', flush=True)
    train_rows = subset(read_pairs(root, csv_path, 'train')[0], a.offset, a.limit)
    val_rows = read_pairs(root, csv_path, 'val')[0] if a.val_every else []
    print(f'[{rank}] Input manifest ready: train={len(train_rows)} val={len(val_rows)}', flush=True)
    if not val_rows and a.val_every:
        raise ValueError('No validation rows')
    val_rows = random.Random(a.seed).sample(val_rows, min(a.val_count, len(val_rows)))
    train_ids = {row['identity'] for row in train_rows}
    val_ids = {row['identity'] for row in val_rows}
    if train_ids & val_ids:
        raise RuntimeError('Found shared train/validation identity')
    if len(train_ids) < 2 and a.negative_prob:
        raise ValueError('Use --negative-prob 0 for a one-identity run')
    inventory = rows_inventory(train_rows, val_rows)
    if world > 1:
        print(f'[{rank}] Input inventory {inventory}', flush=True)
    schedule = Schedule(len(train_rows), a.seed, world, rank)

    extractor = OnlineExtractor(a, dev, '')
    print(f'[{rank}] Frozen online extractor loaded', flush=True)
    sig = fingerprint(extractor.flash.tail)
    extractor.signature = sig
    tail = copy.deepcopy(extractor.flash.tail).float().eval().requires_grad_(False)
    metadata = extractor.metadata(csv_path)
    model = FaceAdapter(channels=tail[0].in_channels, rank=a.rank, rope=not a.no_rope,
                        gain=not a.no_gain, temporal=a.temporal,
                        unconstrained=a.unconstrained, seed=a.seed).to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=.01)
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    contract = dict(world=world, inventory=inventory, grad_accum=a.grad_accum,
                    frames=a.frames_per_step, negative=a.negative_prob, lr=a.lr, lpips=a.lpips)
    step, best, cursor, skipped = 0, float('inf'), 0, 0
    if a.resume:
        state = torch.load(a.resume, map_location='cpu', weights_only=True)
        if (state.get('format') != cache.FORMAT or state['signature'] != sig or
            state['architecture'] != model.cfg or state['extraction'] != metadata or
            state.get('schedule') != contract):
            raise ValueError('Resume requires the same model, input, options, world size and decoder')
        model.load_state_dict(state['adapter'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step, best = state['step'], state['best']
        cursor = state.get('online_cursor', step*a.grad_accum)
        skipped = state.get('skipped_positions', 0)
        if step >= a.max_steps:
            raise ValueError('Set --max-steps above resumed step')
    if rank == 0:
        if not a.resume and a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Choose a new --out folder or pass --resume')
        a.out.mkdir(parents=True, exist_ok=True)
        cache.write_json(a.out/'config.json', dict(options=options, model=model.cfg,
                                                  extraction=metadata, schedule=contract))
        print('trainable parameters:', sum(p.numel() for p in trainable),
              'world:', world, 'device:', dev, 'mode: online', flush=True)
    network = DDP(model, broadcast_buffers=False,
                  device_ids=[dev.index] if dev.type == 'cuda' else None) if world > 1 else model
    perceptual = None
    if a.lpips:
        import lpips
        perceptual = lpips.LPIPS(net='alex').eval().requires_grad_(False).to(dev)

    def save(name):
        cache.atomic_save(dict(format=cache.FORMAT, step=step, best=best, signature=sig,
            adapter=model.state_dict(), architecture=model.cfg, extraction=metadata,
            optimizer=optimizer.state_dict(), options=options, schedule=contract,
            online_cursor=cursor, skipped_positions=skipped), a.out/name)

    def valid_everywhere(value):
        if world == 1:
            return value
        flag = torch.tensor(int(value), device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())


    while step < a.max_steps:
        start_time = time.perf_counter()
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        network.train()
        optimizer.zero_grad(set_to_none=True)
        total = gate = negative = 0.
        observations = 0
        for micro in range(a.grad_accum):
            candidate = None
            current = -1
            for attempt in range(a.max_skips):
                if candidate is None:
                    current = cursor
                    row = train_rows[schedule.at(current)]
                    view = current//schedule.rounds
                    candidate = extractor.extract(row, view, training=True)
                # All ranks advance the same retry cursor. Valid candidates are kept
                # while only unmatched ranks extract another position.
                cursor += 1
                if valid_everywhere(candidate is not None):
                    break
                skipped += 1
                if rank == 0:
                    print('Waiting for all ranks to obtain a valid sample at', current, flush=True)
            else:
                raise RuntimeError('Too many consecutive unmatched online extractions')
            rng = random.Random(a.seed+(current*world+rank)*104729)
            n = len(candidate['frames'])
            start = rng.randint(0, max(0, n-a.frames_per_step))
            candidate['frames'] = candidate['frames'][start:start+a.frames_per_step]
            wrong = rng.random() < a.negative_prob
            if wrong:
                candidate = extractor.negative(candidate, train_rows,
                                               rng.randrange(len(train_rows)))
            sync = network.no_sync() if world > 1 and micro+1 < a.grad_accum else nullcontext()
            with sync:
                loss, stat = clip_objective(network, tail, cache.move(candidate, dev),
                    negative=wrong, supervise_gain=model.cfg['gain'], lpips=perceptual)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at {step}')
                (loss/a.grad_accum).backward()
            total += stat['loss']/a.grad_accum
            gate += stat['gate']/a.grad_accum
            negative += wrong/a.grad_accum
            observations += len(candidate['frames'])
        if any(p.grad is not None for p in tail.parameters()):
            raise RuntimeError('Unexpected frozen decoder gradient')
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        if not a.no_rope and model.p['log_scale'].grad is None:
            raise RuntimeError('FACE_RoPE not connected to loss')
        rope_grad = float(model.p['log_scale'].grad.abs().sum()) if not a.no_rope else 0.
        optimizer.step()
        step += 1
        avg = torch.tensor([total, gate, negative, observations], device=dev)
        if world > 1:
            dist.all_reduce(avg)
        avg = avg.tolist()
        duration = time.perf_counter()-start_time
        peak = torch.cuda.max_memory_allocated(dev)/2**20 if dev.type == 'cuda' else 0.
        perf = torch.tensor([duration, peak], device=dev)
        if world > 1:
            dist.all_reduce(perf, op=dist.ReduceOp.MAX)
        duration, peak = perf.tolist()
        row = dict(step=step, train_loss=avg[0]/world, gate=avg[1]/world,
                   negative_fraction=avg[2]/world, valid_frames=int(avg[3]),
                   grad_norm=float(norm), rope_grad_l1=rope_grad,
                   clips_per_step=world*a.grad_accum, step_seconds=duration,
                   peak_train_mib=peak, online_cursor=cursor, skipped_positions=skipped,
                   mode='online')


        validating = bool(val_rows and (step%a.val_every == 0 or step == a.max_steps))
        if validating:
            model.eval()
            scores = torch.zeros(4, device=dev, dtype=torch.float64)
            with torch.no_grad():
                for val_row in val_rows[rank::world]:
                    value = extractor.extract(val_row, 0, training=False)
                    if value is None:
                        scores[3] += 1
                        continue
                    _, metric = clip_objective(model, tail, cache.move(value, dev),
                                               supervise_gain=False)
                    scores += scores.new_tensor([metric['hf'], metric['hf_base'], 1, 0])
            if world > 1:
                dist.all_reduce(scores)
            hf, baseline, count, rejected = scores.tolist()
            if count < 1:
                raise FloatingPointError('No usable online validation samples')
            value = hf/count
            if not math.isfinite(value):
                raise FloatingPointError('Invalid validation results')
            row.update(val_hf_mae=value, val_base_hf_mae=baseline/count,
                       val_clips=int(count), val_rejected=int(rejected))
            if value < best:
                best = value
                if rank == 0:
                    save('best.pt')
        if rank == 0:
            if step%a.save_every == 0 or step == a.max_steps:
                save(f'step-{step:06d}.pt')
                save('last.pt')
            print(json.dumps(row), flush=True)
            with (a.out/'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(row, allow_nan=False)+'\n')
        if world > 1 and validating:
            dist.all_reduce(torch.zeros(1, device=dev))


def main():
    a = arguments()
    world = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))
    local = int(os.getenv('LOCAL_RANK', '0'))
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        dev = torch.device('cuda', local if world > 1 or dev.index is None else dev.index)
        torch.cuda.set_device(dev)
    if world > 1:
        if a.backend == 'nccl':
            dist.init_process_group('nccl', device_id=dev)
        else:
            dist.init_process_group('gloo')
    try:
        train(a, dev, world, rank)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
