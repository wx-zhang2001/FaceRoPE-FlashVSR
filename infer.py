"""Full-scene RGB inference. One reference photograph per identity; raw input stays intact."""
import argparse
import time
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from face_adapter.flash import Flash
from face_adapter.geometry import Geometry
from face_adapter.model import FaceAdapter,load_adapter
from face_adapter.cache import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flash-root',required=True)
    p.add_argument('--face-root')
    p.add_argument('--checkpoint')
    p.add_argument('--untrained',action='store_true',help='Evaluate the initialized, never-trained adapter')
    p.add_argument('--reference-image',action='append',default=[],help='Repeat once per person')
    p.add_argument('--input-video',required=True,type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--scale',type=int,default=4)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--threshold',type=float,default=.32)
    p.add_argument('--margin',type=float,default=.06)
    p.add_argument('--trust-single',action='store_true',help='Only when user knows both images show the same single person')
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--decode-every',type=int,default=4)
    p.add_argument('--png-dir',type=Path,help='Optional uncompressed RGB output for evaluation')
    a=p.parse_args()
    if a.checkpoint and a.untrained:
        p.error('Choose either --checkpoint or --untrained, not both')
    if a.output.exists() or a.output.resolve()==a.input_video.resolve():
        p.error('Choose a fresh output path')
    if a.scale<1 or a.limit<0 or not 0<=a.strength<=2:
        p.error('Invalid scaling, frame limit or strength')
    if a.decode_every<=0 or a.decode_every%4:
        p.error('--decode-every must be a positive multiple of four')
    if (a.checkpoint or a.untrained) and not a.reference_image and a.strength:
        p.error('Missing --reference-image for guided inference')
    if not -1<=a.threshold<=1 or not 0<=a.margin<=2:
        p.error('Invalid matching thresholds')
    use=bool(a.reference_image and a.strength)
    if use and not (a.face_root and (a.checkpoint or a.untrained)):
        p.error('For guided inference provide --checkpoint or --untrained, and --face-root')
    if a.trust_single and len(a.reference_image)!=1:
        p.error('--trust-single requires exactly one known identity')
    if a.png_dir:
        a.png_dir.mkdir(parents=True,exist_ok=False)
    flash=Flash(a.flash_root,a.device,a.seed,a.decode_every)
    model,geo,refs=None,None,[]
    if use:
        if a.untrained:
            model=FaceAdapter(channels=flash.tail[0].in_channels,seed=a.seed).to(a.device).eval()
        else:
            model,state=load_adapter(a.checkpoint,a.device)
            if flash.signature!=state['signature']:
                raise ValueError('Checkpoint uses a different TCDecoder. Check FlashVSR+ revision and weights.')
            if state['extraction'].get('synthetic'):
                raise ValueError('Smoke-test checkpoints are not usable for production')
        geo=Geometry(a.face_root,a.device)
        for path in a.reference_image:
            with Image.open(path) as img:
                refs.append(geo.reference(ImageOps.exif_transpose(img).convert('RGB')))
    reader=cv2.VideoCapture(str(a.input_video))
    if not reader.isOpened():
        raise OSError(f'Cannot open {a.input_video}')
    writer=None
    temp=a.output.with_name(a.output.stem+'.partial'+a.output.suffix)
    if temp.exists():
        reader.release()
        raise FileExistsError(temp)
    try:
        w=int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))*a.scale
        h=int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))*a.scale
        fps=float(reader.get(cv2.CAP_PROP_FPS)) or 24.
        if not math.isfinite(fps) or fps<=0:
            fps=24.
        if w%2 or h%2:
            raise ValueError('MP4 requires even dimensions. Use an even --scale.')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():
            raise OSError('VideoWriter failed. Check OpenCV/FFmpeg codecs.')
        def images():
            i=0
            while not a.limit or i<a.limit:
                ok,bgr=reader.read()
                if not ok:
                    break
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                if a.scale!=1:
                    rgb=np.asarray(Image.fromarray(rgb).resize((w,h),Image.Resampling.BICUBIC))
                i+=1
                yield rgb
        count=0
        def emit(rgb):
            nonlocal count
            if a.png_dir:
                Image.fromarray(rgb).save(a.png_dir/f'{count:06d}.png')
            writer.write(cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2BGR))
            count+=1
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        result=flash.run(images(),(h,w),geo,refs,model,a.strength,output=emit,
                threshold=a.threshold,margin=a.margin,trust_single=a.trust_single)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
    finally:
        reader.release()
        if writer is not None:
            writer.release()
    check=cv2.VideoCapture(str(temp))
    try:
        if not count or not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT))!=count:
            raise OSError('Encoded video frame count mismatch. Inspect the partial file.')
    finally:
        check.release()
    temp.rename(a.output)
    stats=dict(frames=count,faces_updated=result.hits,reference_count=len(refs),
               adapter_mode='untrained' if a.untrained else 'checkpoint' if a.checkpoint else 'frozen_baseline',
               fps_in=fps,height=h,width=w,processing_seconds=seconds,
               frames_per_second=count/seconds,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    write_json(str(a.output)+'.json',stats)
    print(stats)
    if use and not result.hits:
        print('Warning: no reliable matches. Output used the frozen baseline only.')


if __name__=='__main__':
    main()
