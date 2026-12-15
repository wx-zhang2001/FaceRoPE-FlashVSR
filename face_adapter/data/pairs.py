"""CSV validation, deterministic clip sampling and frame-shared degradation."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def partition(identity):
    code = int(digest(identity)[:8], 16) % 100
    return 'val' if code < 2 else 'test' if code < 4 else 'train'


def read_pairs(root, path, split):
    def resolve(name):
        candidate = (root/name).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError('Path outside dataset root')
        return candidate

    owners, photos, pairs, added = {}, {}, [], set()
    required = {'id', 'identity', 'output_video', 'reference_images'}
    total = missing = duplicates = 0
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'Require CSV fields {sorted(required)}')
        for line, row in enumerate(reader, 2):
            total += 1
            if any(not (row[k] or '').strip() for k in required):
                raise ValueError(f'Empty pairing field at line {line}')
            identity = row['identity'].strip()
            video = resolve(row['output_video'].strip())
            refs = [resolve(x.strip()) for x in row['reference_images'].split(';') if x.strip()]
            if video in owners and owners[video] != identity:
                raise ValueError(f'Conflicting identities for one video at line {line}')
            owners[video] = identity
            for img in refs:
                if photos.setdefault(img, identity) != identity:
                    raise ValueError(f'Conflicting identities for one reference at line {line}')
            if partition(identity) != split:
                continue
            if video in added:
                duplicates += 1
                continue
            usable = [r for r in refs if r.is_file()]
            if not video.is_file() or not usable:
                missing += 1
                continue
            key = digest(video.relative_to(root).as_posix())[:20]
            added.add(video)
            pairs.append(dict(identity=identity, video=video, refs=usable, key=key))
    return pairs, dict(csv_rows=total, missing_in_split=missing, duplicates_in_split=duplicates)


def decode(path, length, rng, training):
    info = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,duration,avg_frame_rate', '-of', 'json', str(path)])
    streams = json.loads(info)['streams']
    if not streams:
        raise ValueError('Video has no picture stream')
    s = streams[0]
    w, h = s['width'], s['height']
    count = int(s['nb_frames']) if str(s.get('nb_frames')).isdigit() else 0
    # Matroska and some fragmented MP4 containers omit nb_frames.
    if count == 0:
        counted = subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
            '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', str(path)])
        count = int(counted.strip())
    if count < length:
        raise ValueError('Not enough frames')
    last = max(0, count-length)
    start = int(rng.integers(last+1)) if training else last//2
    # Frame index selection avoids rounding timestamps for variable frame rates.
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-threads', '2', '-noautorotate',
           '-i', str(path), '-map', '0:v:0', '-vf', f'trim=start_frame={start}:end_frame={start+length}',
           '-fps_mode', 'passthrough', '-frames:v', str(length), '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    raw = subprocess.check_output(cmd)
    if len(raw) != length*h*w*3:
        raise ValueError('Decoded a short or variable-size clip')
    frames = np.frombuffer(raw, np.uint8).reshape(length, h, w, 3)
    return [Image.fromarray(f) for f in frames], start


def jpeg(frame, quality):
    buf = io.BytesIO()
    frame.save(buf, 'JPEG', quality=quality, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert('RGB')


def degrade(frames, cfg, scale, rng):
    w, h = frames[0].size
    def quality(name):
        low, high = cfg[name]
        return int(rng.integers(low, high+1))
    ratio = float(rng.uniform(*cfg['intermediate_ratio']))
    middle = (max(1, round(w*ratio)), max(1, round(h*ratio)))
    lr = (w//scale, h//scale)
    sigma = float(rng.uniform(*cfg['blur_sigma']))
    noise = float(rng.uniform(*cfg['noise_sigma_255']))
    q1, q2 = quality('jpeg_first'), quality('jpeg_second')
    soften = bool(rng.random() < cfg['second_blur_probability'])
    record = dict(profile=cfg['profile'], lq_size=lr, resize=middle, sigma=sigma,
                  noise=noise, jpeg=[q1, q2], blur_again=soften)
    result = []
    for frame in frames:
        mid = frame.filter(ImageFilter.GaussianBlur(sigma)).resize(middle, Image.Resampling.LANCZOS)
        mid = jpeg(mid, q1)
        if soften:
            mid = mid.filter(ImageFilter.GaussianBlur(.6))
        down = np.asarray(mid.resize(lr, Image.Resampling.BICUBIC), dtype='f')
        down += rng.standard_normal(down.shape, dtype=np.float32)*noise
        low = jpeg(Image.fromarray(down.round().clip(0, 255).astype('uint8')), q2)
        result.append(low.resize((w, h), Image.Resampling.BICUBIC))
    return result, record


def sample(row, size, length, cfg, scale, seed, training):
    rng = np.random.default_rng(seed)
    frames, start = decode(row['video'], length, rng, training)
    pos = int(rng.integers(len(row['refs']))) if training else 0
    with Image.open(row['refs'][pos]) as source:
        reference = ImageOps.exif_transpose(source).convert('RGB')
    flip = training and bool(rng.integers(2))
    if flip:
        reference = ImageOps.mirror(reference)
    # Full field of view: one aspect-preserving transform and symmetric edge padding.
    w, h = frames[0].size
    tw, th = size
    ratio = min(tw/w, th/h)
    rw, rh = max(1, round(w*ratio)), max(1, round(h*ratio))
    left, top = (tw-rw)//2, (th-rh)//2
    hq = []
    for frame in frames:
        resized = np.asarray(frame.resize((rw, rh), Image.Resampling.BICUBIC))
        full = np.pad(resized, ((top, th-rh-top), (left, tw-rw-left), (0, 0)), mode='edge')
        hq.append(Image.fromarray(full[:, ::-1] if flip else full))
    lq, record = degrade(hq, cfg, scale, rng)
    record.update(flip=flip, content_size=[rw, rh], reference_index=pos)
    return dict(reference=reference, start_frame=start, hq=hq, lq=lq, degradation=record)
