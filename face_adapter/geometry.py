"""One unambiguous reference per person, independent of the full-frame SR path."""
import numpy as np
from .alignment import face_square
from .identity import FaceMatcher
from .surface import make_reference, build_tree, match_surface, roi_box, reject_overlap, associate


class Geometry:
    def __init__(self, root, device, det_size=640):
        from .reconstruction import SurfaceProjector
        self.faces = FaceMatcher(root, det_size)
        self.projector = SurfaceProjector(root, device)

    def reference(self, image):
        rgb = np.asarray(image)
        faces = self.faces.detect(rgb)
        if len(faces) != 1:
            raise ValueError(f'Expected one face in reference photo, detected {len(faces)}')
        vector = self.faces.describe(rgb, faces[0]['kps'])
        patch, marks = face_square(image, faces[0])
        identity, xyz, mask = self.projector.project(patch, marks)
        ref = make_reference(np.asarray(patch), xyz, mask)
        return dict(ref=ref, tree=build_tree(ref), id=identity, vector=vector)

    def frame(self, rgb, refs, t, threshold=.32, margin=.06, trust_single=False):
        faces = self.faces.detect(rgb)
        if not faces or not refs:
            return []
        if trust_single and len(faces) == len(refs) == 1:
            pairs = [(0, 0, 1.)]
        else:
            enc = np.stack([self.faces.describe(rgb, f['kps']) for f in faces])
            scores = np.stack([r['vector'] for r in refs]) @ enc.T
            pairs = associate(scores, threshold, margin)
        h, w = rgb.shape[:2]
        observations = []
        for person, j, score in pairs:
            info, face = refs[person], faces[j]
            x, y, r, b = roi_box(face['bbox'], h, w)
            if min(b-y, r-x) < 16:
                continue
            marks = face['kps'] - np.array([x, y], dtype='f')
            try:
                _, xyz, mask = self.projector.project(rgb[y:b, x:r], marks, info['id'])
            except ValueError:
                continue
            conf = face['score'] * np.clip((score-threshold+.15)/.35, 0., 1.)
            obs = match_surface(xyz, mask, info['ref'], info['tree'], conf)
            if obs is not None:
                obs.update(box=(x, y, r, b), person=person, t=t)
                observations.append(obs)
        return reject_overlap(observations, h, w)
