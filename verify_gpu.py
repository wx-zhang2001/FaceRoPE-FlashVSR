"""Real-backbone round-trip check. Uses input RGB as a diagnostic target only, not for reporting SR gains."""
import argparse
from pathlib import Path
import tempfile
import cv2
import numpy as np
from PIL import Image
import torch
from face_adapter import cache
from face_adapter.flash import Flash
from face_adapter.geometry import Geometry
from face_adapter.model import FaceAdapter,tensors,insert
from face_adapter.objective import full_features,clip_objective
from face_adapter.surface import support_stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flash-root',required=True)
    p.add_argument('--face-root',required=True)
    p.add_argument('--input-video',required=True)
    p.add_argument('--reference-image',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--scale',type=int,default=1)
    p.add_argument('--frames',type=int,default=17)
    p.add_argument('--trust-single',action='store_true')
    a=p.parse_args()
    if a.scale<1 or a.frames<1:
        p.error('Scale and frame count must be positive')
    flash=Flash(a.flash_root,a.device)
    geo=Geometry(a.face_root,a.device)
    with Image.open(a.reference_image) as im:
        info=geo.reference(im.convert('RGB'))
    capture=cv2.VideoCapture(a.input_video)
    video=[]
    try:
        for _ in range(a.frames):
            ok,x=capture.read()
            if not ok:
                break
            frame=Image.fromarray(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))
            if a.scale!=1:
                frame=frame.resize((frame.width*a.scale,frame.height*a.scale),Image.Resampling.BICUBIC)
            video.append(np.asarray(frame))
    finally:
        capture.release()
    if not video:
        raise ValueError('No decoded input')
    size=video[0].shape[:2]
    base=[]
    trace=flash.run(video,size,geo,[info],capture=True,output=base.append,trust_single=a.trust_single)
    if not trace.cached:
        raise ValueError('No matched faces. Inspect inputs and detection before training.')
    print('Surface support',support_stats(trace.cached))
    for o in trace.cached:
        x,y,r,b=o['box']
        o['target']=torch.from_numpy(video[o['t']][y:b,x:r].copy()).permute(2,0,1)
    with tempfile.TemporaryDirectory() as tmp:
        sig=cache.write_tail(tmp,flash.tail)
        tail,_=cache.load_tail(tmp,a.device)
        path=Path(tmp)/'smoke.pt'
        cache.atomic_save(dict(format=cache.FORMAT,signature=sig,ref=tensors(info['ref']),
                               frames=trace.cached[:2]),path)
        batch=cache.move(cache.read(path,sig),a.device)
    # Check every captured timestamp, including the transition after the first 13 frames.
    with torch.no_grad():
        for raw in trace.cached:
            o=tensors(raw,a.device)
            x,y,r,b=o['box']
            local=tail(full_features(o))[0].clamp(0,1).permute(1,2,0).cpu().numpy()*255.
            error=float(abs(local[3:-3,3:-3]-base[o['t']][y:b,x:r][3:-3,3:-3]).mean())
            if not np.isfinite(error) or error>4:
                raise RuntimeError(f'Unexpected tail replay error at frame {o["t"]}: {error}')
    if len(video)>13 and not any(o['t']>=13 for o in trace.cached):
        print('Warning: no matched observations after the segment boundary.')
    model=FaceAdapter().to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1.e-4)
    loss,_=clip_objective(model,tail,batch)
    loss.backward()
    grad=model.p['log_scale'].grad
    if grad is None or not torch.isfinite(grad).all() or grad.abs().sum()==0:
        raise RuntimeError('Inspect FACE_RoPE gradient and candidate counts')
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    model.eval()
    guided=[]
    flash.run(video,size,geo,[info],adapter=model,output=guided.append,trust_single=a.trust_single)
    if len(base)!=len(guided) or len(base)!=len(video):
        raise RuntimeError('Decoded frame count mismatch')
    with torch.no_grad():
        proposed=model(batch['ref'],batch['frames'])
        for o,(delta,g) in zip(batch['frames'],proposed):
            feature=full_features(o)
            for name,frames,ft in [('base',base,feature),('guided',guided,insert(feature,o['indices'],delta*g[:,:,None]))]:
                x,y,r,b=o['box']
                local=tail(ft)[0].clamp(0,1).permute(1,2,0).cpu().numpy()*255.
                native=frames[o['t']][y:b,x:r]
                mae=float(abs(local[3:-3,3:-3]-native[3:-3,3:-3]).mean())
                print(name,'frame',o['t'],'FP32 replay vs BF16 native, 8-bit MAE',mae)
                if not np.isfinite(mae) or mae>4:
                    raise RuntimeError('Check the official decoder layout, time alignment and precision')
    print('Diagnostic only: one update on input RGB, gradient L1',float(grad.abs().sum()),
          'frames',len(base),'no checkpoint saved')


if __name__=='__main__':
    main()
