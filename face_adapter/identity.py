"""Inference for the two Buffalo-L ONNX assets. All external images are RGB."""
from pathlib import Path

import numpy as np


def decode_scrfd(outputs, side, threshold=.5, iou_limit=.4):
    """Decode stride-normalized boxes/landmarks for the 9-output, 2-anchor model."""
    if len(outputs) != 9:
        raise ValueError("Expected det_10g with 3 score, 3 box and 3 keypoint outputs")
    levels = []
    for level, stride in enumerate((8, 16, 32)):
        scores = outputs[level].reshape(-1)
        n = side // stride
        if scores.size != 2*n*n:
            raise ValueError("Unexpected detector anchor grid")
        keep = np.flatnonzero(scores >= threshold)
        if not keep.size:
            continue
        row, col = np.divmod(keep // 2, n)
        center = np.column_stack([col, row]).astype('f') * stride
        offsets = outputs[level+3].reshape(-1, 4)[keep] * stride
        points = outputs[level+6].reshape(-1, 5, 2)[keep] * stride + center[:, None]
        levels.append(np.column_stack([center-offsets[:, :2], center+offsets[:, 2:],
                                       scores[keep], points.reshape(-1, 10)]))
    if not levels:
        return []
    rows = np.concatenate(levels)
    rows = rows[np.isfinite(rows).all(1) & (rows[:, 2:4] > rows[:, :2]).all(1)]
    area = np.prod(rows[:, 2:4]-rows[:, :2], axis=1)
    order = np.argsort(-rows[:, 4])
    faces = []
    while len(order):
        idx, order = order[0], order[1:]
        box = rows[idx]
        faces.append(dict(bbox=box[:4].copy(), score=float(box[4]), kps=box[5:].reshape(5, 2).copy()))
        lo = np.maximum(rows[order, :2], box[:2])
        hi = np.minimum(rows[order, 2:4], box[2:4])
        overlap = np.maximum(hi-lo, 0).prod(1)
        order = order[overlap <= iou_limit*(area[idx]+area[order]-overlap)]
    return faces


def similarity(src, dst):
    """Least squares x'=a*x-b*y+tx, y'=b*x+a*y+ty, with no reflection."""
    x, y = np.asarray(src, dtype=float).T
    ones = np.ones_like(x)
    zeros = np.zeros_like(x)
    system = np.vstack([np.column_stack([x, -y, ones, zeros]),
                        np.column_stack([y, x, zeros, ones])])
    pars, _, rank, _ = np.linalg.lstsq(system, np.asarray(dst).T.flatten(), rcond=None)
    if rank < 4 or not np.isfinite(pars).all():
        raise ValueError("Degenerate identity landmarks")
    a, b, tx, ty = pars
    return np.array([[a, -b, tx], [b, a, ty]], dtype='f')


class FaceMatcher:
    def __init__(self, root, side=640):
        import onnxruntime as ort
        import onnx
        folder = Path(root) / 'insightface_models/models/buffalo_l'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1

        def load(name):
            return ort.InferenceSession(str(folder/name), sess_options=options,
                                        providers=['CPUExecutionProvider'])

        self.det = load('det_10g.onnx')
        self.rec = load('w600k_r50.onnx')
        shape = self.det.get_inputs()[0].shape[-2:]
        if all(isinstance(x, int) and x > 0 for x in shape):
            if shape[0] != shape[1]:
                raise ValueError('Expected square detector input')
            side = shape[0]
        self.side = side
        graph = onnx.load(str(folder/'w600k_r50.onnx'), load_external_data=False).graph
        ops = {node.op_type for node in list(graph.node)[:8]}
        self.embedded_norm = 'Sub' in ops and bool(ops & {'Mul', 'Div'})

    @staticmethod
    def run(session, rgb, center, scale):
        pixels = (np.asarray(rgb, dtype='f')-center)/scale
        x = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        return session.run(None, {session.get_inputs()[0].name: x})

    def detect(self, rgb):
        import cv2
        h, w = rgb.shape[:2]
        gain = self.side / max(h, w)
        nw, nh = max(1, round(gain*w)), max(1, round(gain*h))
        canvas = np.zeros((self.side, self.side, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh))
        faces = decode_scrfd(self.run(self.det, canvas, 127.5, 128.), self.side)
        factors = np.array([w/nw, h/nh], dtype='f')
        for face in faces:
            face['bbox'] *= np.tile(factors, 2)
            face['kps'] *= factors
        return faces

    def describe(self, rgb, landmarks):
        import cv2
        # Landmark convention of the 112-pixel ArcFace recognition checkpoint.
        targets = [(38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
                   (41.5493, 92.3655), (70.7299, 92.2041)]
        aligned = cv2.warpAffine(rgb, similarity(landmarks, targets), (112, 112))
        norm = (0., 1.) if self.embedded_norm else (127.5, 127.5)
        descriptor = self.run(self.rec, aligned, *norm)[0].ravel()
        return descriptor / max(float(np.linalg.norm(descriptor)), 1e-8)
