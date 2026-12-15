"""Run official FlashVSR+ Turbo on project-degraded data and make a 3-panel video."""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from face_adapter.data.pairs import sample


def choose_row(root, csv_path, seed):
    videos = {p.stem: p.resolve() for p in (root / 'genvideo').rglob('*.mp4')}
    rng = random.Random(seed)
    chosen = None
    count = 0
    with csv_path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            video = videos.get((row.get('id') or '').strip())
            if video is None:
                continue
            refs = []
            for value in (row.get('reference_images') or '').split(';'):
                path = (root / value.strip()).resolve()
                if path.is_relative_to(root) and path.is_file():
                    refs.append(path)
            if not refs:
                continue
            count += 1
            if rng.randrange(count) == 0:
                chosen = dict(row, video=video, refs=refs)
    if chosen is None:
        raise RuntimeError('No usable video/reference pair found')
    return chosen, count


def write_video(path, frames, fps):
    with imageio.get_writer(path, fps=fps, codec='libx264', quality=8,
                            macro_block_size=None) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))


def read_video(path):
    with imageio.get_reader(path) as reader:
        return [np.asarray(frame, dtype=np.uint8) for frame in reader]


def panel_canvas(frames, labels):
    height, width = frames[0].shape[:2]
    header = 80
    if any(frame.shape[:2] != (height, width) for frame in frames):
        raise ValueError(f'Panel size mismatch: {[frame.shape for frame in frames]}')
    canvas = np.zeros((height + header, width * len(frames), 3), dtype=np.uint8)
    for index, (frame, label) in enumerate(zip(frames, labels)):
        canvas[header:, index * width:(index + 1) * width] = frame
        size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        x = index * width + max(12, (width - size[0]) // 2)
        y = (header + size[1]) // 2
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--flash-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--frames', type=int, default=17)
    parser.add_argument('--height', type=int, default=768)
    parser.add_argument('--width', type=int, default=1344)
    parser.add_argument('--scale', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--attn-kernel', default='sdpa',
                        choices=['auto', 'sdpa', 'block_sparse', 'triton_block_sparse'])
    args = parser.parse_args()
    if args.frames < 5 or args.frames % 4 != 1:
        parser.error('Use 4n+1 frames with n >= 1')
    if args.output_dir.exists():
        parser.error('Choose a fresh output directory')

    root = args.data_root.resolve()
    flash_root = args.flash_root.resolve()
    csv_path = (args.csv or root / 'face_ref_pairs_100k.csv').resolve()
    row, available = choose_row(root, csv_path, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = json.loads((PROJECT_ROOT / 'configs/degradation.json').read_text())
    item = sample(row, (args.width, args.height), args.frames, config,
                  args.scale, args.seed + 1, training=False)
    fps = float(row.get('fps') or 24)
    if not np.isfinite(fps) or fps <= 0:
        fps = 24.0

    degraded_path = args.output_dir / 'degraded.mp4'
    gt_path = args.output_dir / 'ground_truth.mp4'
    turbo_input_path = args.output_dir / 'turbo_input_padded.mp4'
    baseline_path = args.output_dir / 'flashvsr_plus_turbo_padded.mp4'
    cropped_baseline_path = args.output_dir / 'flashvsr_plus_turbo.mp4'
    comparison_path = args.output_dir / 'comparison_degraded_gt_turbo.mp4'
    write_video(degraded_path, item['lq'], fps)
    write_video(gt_path, item['hq'], fps)
    pad_h, pad_w = (-args.height) % 128, (-args.width) % 128
    inference_height, inference_width = args.height + pad_h, args.width + pad_w
    turbo_input = [np.pad(np.asarray(frame), ((0, pad_h), (0, pad_w), (0, 0)),
                          mode='edge') for frame in item['lq']]
    write_video(turbo_input_path, turbo_input, fps)

    command = [
        sys.executable, '-m', 'inference.run_stream',
        '--input', str(turbo_input_path), '--output', str(baseline_path),
        '--height', str(inference_height), '--width', str(inference_width),
        '--max-frames', str(args.frames), '--device', args.device,
        '--mode', 'turbo', '--attn-kernel', args.attn_kernel, '--seed', str(args.seed),
        '--serial-tiny-decoder', '--decode-every', '4', '--no-color-correction',
    ]
    metadata = dict(
        selected_video=row['id'], identity=row['identity'], available_pairs=available,
        source_video=str(row['video']), csv_video=row['output_video'],
        source_is_generated_pseudo_gt=True, start_frame=item['start_frame'],
        frames=args.frames, fps=fps, height=args.height, width=args.width,
        inference_height=inference_height, inference_width=inference_width,
        edge_padding=[pad_h, pad_w], seed=args.seed, degradation_seed=args.seed + 1,
        degradation=item['degradation'], degraded_video_is_final_upsampled_lq=True,
        inference_mode='turbo', attention_backend=args.attn_kernel, command=command,
    )
    (args.output_dir / 'metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: metadata[k] for k in (
        'selected_video', 'source_video', 'start_frame', 'degradation')}, indent=2), flush=True)
    print('Running official FlashVSR+ Turbo:', ' '.join(command), flush=True)

    env = os.environ.copy()
    env['PYTHONPATH'] = str(flash_root) + os.pathsep + env.get('PYTHONPATH', '')
    env['PYTHONUNBUFFERED'] = '1'
    log_path = args.output_dir / 'turbo_inference.log'
    with log_path.open('w') as log:
        result = subprocess.run(command, cwd=flash_root, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'FlashVSR+ Turbo failed with code {result.returncode}; see {log_path}')

    degraded = read_video(degraded_path)
    ground_truth = read_video(gt_path)
    padded_baseline = read_video(baseline_path)
    baseline = [frame[:args.height, :args.width] for frame in padded_baseline]
    write_video(cropped_baseline_path, baseline, fps)
    counts = [len(degraded), len(ground_truth), len(baseline)]
    if counts != [args.frames] * 3:
        raise RuntimeError(f'Frame count mismatch: {counts}, expected {args.frames}')
    labels = ['Degraded (project pipeline)', 'Ground Truth', 'FlashVSR+ Turbo']
    with imageio.get_writer(comparison_path, fps=fps, codec='libx264', quality=8,
                            macro_block_size=None) as writer:
        for index, frames in enumerate(zip(degraded, ground_truth, baseline)):
            canvas = panel_canvas(frames, labels)
            if index == 0:
                imageio.imwrite(args.output_dir / 'comparison_preview.png', canvas)
            writer.append_data(canvas)
    metadata.update(status='completed', frame_counts=counts,
                    comparison_frames=args.frames, comparison_size=[args.width * 3, args.height + 80],
                    outputs=dict(degraded=str(degraded_path), ground_truth=str(gt_path),
                                 turbo=str(cropped_baseline_path), turbo_padded=str(baseline_path),
                                 turbo_input=str(turbo_input_path), comparison=str(comparison_path),
                                 preview=str(args.output_dir / 'comparison_preview.png'),
                                 inference_log=str(log_path)))
    (args.output_dir / 'metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(metadata['outputs'], indent=2), flush=True)
    print('Turbo comparison completed successfully.', flush=True)


if __name__ == '__main__':
    main()
