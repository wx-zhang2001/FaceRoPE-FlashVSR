"""Read only the shape and motion heads needed from a 3DDFA-V3 ResNet50 checkpoint."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
from torch import nn

from .alignment import alignment


def coefficient_net(state):
    from torchvision.models import resnet50
    # Torchvision's avgpool + flatten turns the seven 1x1 convolutions into
    # one affine map. Exclude illumination and albedo rows entirely.
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    trunk = resnet50(weights=None)
    trunk.fc = nn.Identity()
    trunk.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith('backbone.')},
                          strict=True)
    readout = nn.Linear(2048, 150)
    with torch.no_grad():
        for field, param in readout.named_parameters():
            rows = [state[f'final_layers.{i}.{field}'] for i in (0, 1, 3, 5, 6)]
            param.copy_(torch.cat(rows).reshape_as(param))
    return nn.Sequential(trunk, readout).eval().requires_grad_(False)


def rotation(angles):
    # Compose the three axis rotations in X,Y,Z application order.
    out = torch.eye(3, device=angles.device)
    for index, theta in enumerate(angles):
        axis = torch.eye(3, device=angles.device)[index]
        cross = torch.linalg.cross(axis.expand(3, 3), torch.eye(3, device=angles.device)).T
        mat = torch.eye(3, device=angles.device) + theta.sin()*cross + (1-theta.cos())*(cross@cross)
        out = mat @ out
    return out


class SurfaceProjector:
    def __init__(self, root, device):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.device = torch.device(device)
        self.ctx = dr.RasterizeCudaContext(device=self.device)
        folder = Path(root)/'DDFAV3'
        state = torch.load(folder/'net_recon.pth', map_location='cpu', weights_only=True)
        self.net = coefficient_net(state['net_recon']).to(device)
        lm = loadmat(folder/'similarity_Lm3D_all.mat')['lm']
        self.template = np.stack([(lm[36]+lm[39])/2, (lm[42]+lm[45])/2, lm[30], lm[48], lm[54]])
        # The legacy face model is a pickled dictionary. Use trusted assets only.
        mesh = np.load(folder/'face_model.npy', allow_pickle=True).item()

        def gpu(field, dtype=torch.float32):
            return torch.as_tensor(mesh[field], dtype=dtype, device=self.device).contiguous()

        self.mean = gpu('u').flatten()
        self.identity, self.expression = gpu('id'), gpu('exp')
        self.tri = gpu('tri', torch.int32)
        xyz = self.mean.reshape(-1, 3)
        lo, hi = xyz.amin(0), xyz.amax(0)
        self.colors = ((2*xyz-hi-lo)/(hi-lo).max())[None].contiguous()
        if self.tri.ndim != 2 or self.tri.shape[1] != 3 or self.tri.min() < 0 or self.tri.max() >= len(xyz):
            raise ValueError("Expected zero-based triangular face indices")

    @torch.no_grad()
    def project(self, image, points, identity=None):
        import cv2
        rgb = np.asarray(image)
        h, w = rgb.shape[:2]
        transform = alignment(self.template, points, h)
        crop = cv2.warpAffine(rgb, transform, (224, 224), flags=cv2.INTER_CUBIC)
        tensor = torch.as_tensor(crop, device=self.device).permute(2, 0, 1)[None].float()/255
        fitted, emotion, angles, shift = self.net(tensor)[0].split([80, 64, 3, 3])
        if identity is None:
            identity = fitted.clone()
        shape = self.mean + self.identity@identity + self.expression@emotion
        camera = shape.reshape(-1, 3) @ rotation(angles).T + shift
        x, y, z = camera.unbind(1)
        depth = 10.-z
        # Clip coordinates for 224x224, f=1015, near=5, far=15, y points down in RGB.
        clip = torch.stack([x*(1015/112), -y*(1015/112), 2*depth-15, depth], 1)
        rast, _ = self.dr.rasterize(self.ctx, clip[None].contiguous(), self.tri, (224, 224))
        xyz, _ = self.dr.interpolate(self.colors, rast, self.tri)
        mask = (rast[..., 3:] > 0).float()
        rgba = torch.cat([xyz*mask, mask], -1)[0].cpu().numpy()
        field = cv2.warpAffine(rgba, transform, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return identity, field[..., :3], field[..., 3:]
