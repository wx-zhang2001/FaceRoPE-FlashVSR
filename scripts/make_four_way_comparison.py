"""Create a four-panel LQ / GT / FlashVSR+ Turbo / ours comparison video."""
import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def read(path):
    with imageio.get_reader(path) as reader:
        return [np.asarray(frame, dtype=np.uint8) for frame in reader]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degraded', type=Path, required=True)
    parser.add_argument('--ground-truth', type=Path, required=True)
    parser.add_argument('--turbo', type=Path, required=True)
    parser.add_argument('--ours', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=24.)
    args = parser.parse_args()
    if args.output.exists() or args.preview.exists():
        parser.error('Choose fresh output paths')
    groups = [read(args.degraded), read(args.ground_truth), read(args.turbo), read(args.ours)]
    counts = [len(group) for group in groups]
    if not counts[0] or len(set(counts)) != 1:
        raise ValueError(f'Frame count mismatch: {counts}')
    shape = groups[0][0].shape
    if any(frame.shape != shape for group in groups for frame in group):
        raise ValueError('All input frames must have identical dimensions')
    height, width = shape[:2]
    labels = ['Low-quality Input', 'Ground Truth', 'FlashVSR+ Turbo', 'Ours (Untrained Adapter)']
    header = 80
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.output, fps=args.fps, codec='libx264', quality=8,
                            macro_block_size=None) as writer:
        for index, frames in enumerate(zip(*groups)):
            canvas = np.zeros((height+header, width*4, 3), dtype=np.uint8)
            for panel, (frame, label) in enumerate(zip(frames, labels)):
                canvas[header:, panel*width:(panel+1)*width] = frame
                size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .85, 2)
                x = panel*width + max(12, (width-size[0])//2)
                y = (header+size[1])//2
                cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                            .85, (255, 255, 255), 2, cv2.LINE_AA)
            if index == 0:
                imageio.imwrite(args.preview, canvas)
            writer.append_data(canvas)
    metadata = dict(frame_count=counts[0], fps=args.fps,
                    panel_size=[width, height], comparison_size=[width*4, height+header],
                    order=labels, inputs=dict(degraded=str(args.degraded),
                    ground_truth=str(args.ground_truth), turbo=str(args.turbo), ours=str(args.ours)),
                    output=str(args.output), preview=str(args.preview))
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
