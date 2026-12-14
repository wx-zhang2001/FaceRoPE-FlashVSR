"""Diagnostic GT optimization for the selected hook. Never use as a restoration baseline."""
import argparse
from pathlib import Path
import torch
from face_adapter import cache
from face_adapter.kernel import constants
from face_adapter.objective import full_features,mean,high,blur,psnr
from face_adapter.model import insert,tensors


def probe(mode,tail,o,steps,lr):
    feat=full_features(o)
    target=o['target'].float()[None]/255
    ids=o['indices']
    n,c=len(ids),feat.shape[1]
    ac=torch.as_tensor(constants()['ac'],device=feat.device)
    mask=o['mask'].float()[None,None].clone()
    mask[:,:,:3,:]=mask[:,:,-3:,:]=0.
    mask[:,:,:,:3]=mask[:,:,:,-3:]=0.
    base=tail(feat)
    scale=(feat.square().mean()+1.e-6).sqrt()
    dim=8 if mode=='rank8' else c
    params=[torch.nn.Parameter(feat.new_zeros(n,4 if mode=='free' else 3,dim))]
    if mode=='rank8':
        params.append(torch.nn.Parameter(torch.randn(8,c,device=feat.device)*.1))
    opt=torch.optim.Adam(params,lr=lr)
    best=None
    for i in range(steps+1):
        mat=params[0]@params[1] if mode=='rank8' else params[0]
        if mode=='free':
            delta=mat
        else:
            delta=ac.T@mat
        delta=.3*scale*delta/delta.square().mean((1,2),keepdim=True).clamp_min(1.).sqrt()
        y=tail(insert(feat,ids,delta))
        hf=mean(high(y-target).abs(),mask)
        color=mean(blur(y-base,9).abs(),mask)
        loss=hf+.25*mean((y-target).abs(),mask)+.25*color
        if not torch.isfinite(loss):
            raise FloatingPointError('Divergent oracle')
        if best is None or float(loss.detach())<best['objective']:
            best=dict(step=i,objective=float(loss.detach()),hf=float(hf.detach()),
                      low_drift=float(color.detach()),psnr=psnr(mean((y-target).square(),mask).detach()))
        if mode=='baseline' or i==steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--split',default='val',choices=['train','val'])
    p.add_argument('--limit',type=int,default=3)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--lr',type=float,default=.035)
    p.add_argument('--out',type=Path,default=Path('oracle.json'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    torch.manual_seed(2026)
    tail,sig=cache.load_tail(a.cache,a.device)
    results=[]
    for path in cache.paths(a.cache,a.split)[:a.limit]:
        obj=cache.read(path,sig)
        frame=tensors(obj['frames'][len(obj['frames'])//2],a.device)
        row={'clip':path.name,'frame':frame['t']}
        for mode in ['baseline','free','haar','rank8']:
            row[mode]=probe(mode,tail,frame,a.steps,a.lr)
        results.append(row)
        print(row)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    cache.write_json(a.out,dict(uses_ground_truth=True,diagnostic_only=True,results=results))


if __name__=='__main__':
    main()
