"""Coordinate conventions for fitting an aligned 224-pixel face and mapping it back."""
import numpy as np
from PIL import Image


def face_square(image, face, size=512):
    box = np.asarray(face['bbox']).reshape(2, 2)
    side = float((box[1]-box[0]).max())*1.4
    if not np.isfinite(side) or side < 4:
        raise ValueError("Invalid reference crop")
    origin = box.mean(0)-side/2
    ratio = side/size
    # Maintain a square even for subjects partially outside the frame.
    patch = image.transform((size, size), Image.Transform.AFFINE,
                            (ratio, 0, origin[0], 0, ratio, origin[1]),
                            resample=Image.Resampling.BICUBIC)
    return patch, (face['kps']+.5-origin)/ratio-.5


def alignment(template, landmarks, height):
    """Fit a weak-perspective camera and center the crop at the estimated translation."""
    xyz = np.column_stack([template, np.ones(5)])
    uv = np.array(landmarks, dtype=float, copy=True)
    uv[:, 1] = height-1-uv[:, 1]
    camera, _, rank, _ = np.linalg.lstsq(xyz, uv, rcond=None)
    pixels = np.linalg.norm(camera[:3], axis=0).mean()
    if rank < 3 or not np.isfinite(pixels) or pixels < 1e-4:
        raise ValueError("Invalid facial projection")
    resize = 102./pixels
    cx, cy = camera[3]
    return np.array([[resize, 0., 111.5-resize*cx],
                     [0., resize, 111.5-resize*(height-1-cy)]], dtype='f')
