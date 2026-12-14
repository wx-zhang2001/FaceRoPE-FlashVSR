"""Check path layout, upstream source identity, CUDA and optional 3D initialization."""
import argparse
import hashlib
import shutil
from importlib.util import find_spec
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flash-root',type=Path,required=True)
    p.add_argument('--face-root',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--load',action='store_true',help='Also construct both frozen networks')
    a=p.parse_args()
    fail=[]
    for binary in ('ffmpeg','ffprobe'):
        if not shutil.which(binary):
            fail.append('Missing executable: '+binary)
    for name in ['numpy','torch','torchvision','einops','cv2','PIL','scipy','safetensors','nvdiffrast','onnx','onnxruntime','imageio','tqdm']:
        if find_spec(name) is None:
            fail.append(f'Missing package {name}')
    for root,files in [
        (a.flash_root,['ckpts/TCDecoder.ckpt','ckpts/turbo/dit.safetensors','ckpts/turbo/lq_proj_in.safetensors',
          'prompt_tensor/posi_prompt.pth','inference/decoders/tiny_model.py','inference/runners/stream.py']),
        (a.face_root,['DDFAV3/net_recon.pth','DDFAV3/face_model.npy','DDFAV3/similarity_Lm3D_all.mat',
          'insightface_models/models/buffalo_l/det_10g.onnx','insightface_models/models/buffalo_l/w600k_r50.onnx'])]:
        for name in files:
            path=root/name
            if not path.is_file():
                fail.append(f'Missing file {path}')
                continue
            with path.open('rb') as f:
                start=f.read(128)
            if not start or start.startswith(b'version https://git-lfs'):
                fail.append(f'Empty file or Git LFS pointer {path}')
    if find_spec('torch'):
        import torch
        print('PyTorch',torch.__version__,'CUDA',torch.version.cuda)
        if not torch.cuda.is_available():
            fail.append('Extraction and deployment need a CUDA device')
        else:
            with torch.cuda.device(a.device):
                if not torch.cuda.is_bf16_supported():
                    fail.append('This configuration requires BF16 support')
    tiny=a.flash_root/'inference/decoders/tiny_model.py'
    if tiny.exists() and hashlib.sha256(tiny.read_bytes()).hexdigest()!='85369a0fcd41073a2acc1050cfeb37a85d123e84c12cbee6339bb4308dc04ac6':
        print('Warning: tiny_model.py differs from the pinned upstream revision. Run the decoder test.')
    if fail:
        raise SystemExit('\n'.join(fail))
    if a.load:
        from face_adapter.flash import Flash
        from face_adapter.geometry import Geometry
        flash=Flash(a.flash_root,a.device)
        Geometry(a.face_root,a.device)
        print('Frozen TCDecoder tail SHA256',flash.signature)
    print('Preflight passed. This is not a training or quality test.')


if __name__=='__main__':
    main()
