"""Patch losses and reporting in [0,1] RGB. Never use GT to select queries."""
import math
import torch
from torch.nn import functional as F
from .model import insert


def blur(x, size=5):
    return F.avg_pool2d(x,size,1,size//2,count_include_pad=False)


def high(x):
    return x-blur(x)


def mean(x,m):
    return (x*m).sum()/(m.sum().clamp_min(1)*x.shape[1])


def psnr(x):
    return -10*math.log10(max(float(x),1.e-12))


def full_features(obs):
    f=obs['feat'].float().permute(2,0,1)[None]
    return F.interpolate(f,scale_factor=2,mode='nearest')


def perceptual_distance(net, image, target):
    if min(image.shape[-2:]) < 64:
        size = [max(d, 64) for d in image.shape[-2:]]
        image, target = [F.interpolate(x, size=size, mode='bilinear', align_corners=False)
                         for x in (image, target)]
    return net(2*image.clamp(0, 1)-1, 2*target-1).mean()


def frame_loss(tail,obs,delta,g,negative=False,supervise_gain=True,lpips=None):
    feat=full_features(obs)
    gt=obs['target'].float()[None]/255
    ids=obs['indices']
    visible=obs['mask'].float()[None,None]
    valid=torch.zeros_like(visible)
    valid[:,:,3:-3,3:-3]=1.
    fg=visible*valid
    bg=(1.-visible)*valid
    with torch.no_grad():
        base=tail(feat)
        if negative:
            gt=base
        if supervise_gain:
            trial=tail(insert(feat,ids,delta))
            # The frozen head is nonlinear. This is a local secant approximation,
            # not the exact optimizer for the nonlinear decoder.
            effect=high(trial-base)
            need=high(gt-base)
            numerator=blur((effect*need).mean(1,True),7)
            denominator=blur(effect.square().mean(1,True),7)
            label=(F.avg_pool2d(numerator,2)/(F.avg_pool2d(denominator,2)+1.e-7)).clamp(0,1)
            label=label.flatten()[ids]
    restored=tail(insert(feat,ids,delta*g[:,:,None]))
    err=restored-gt
    change=restored-base
    lrec=mean(err.abs(),fg)
    lhf=mean(high(err).abs(),fg)
    lpre=mean(blur(change,9).abs(),fg)+mean(change.abs(),bg)
    lg=F.smooth_l1_loss(g[:,0],label) if supervise_gain else g.new_zeros(())
    loss=lrec+1.5*lhf+.35*lpre+.01*lg
    if lpips is not None and not negative:
        perceptual=perceptual_distance(lpips,restored,gt)
        loss=loss+.03*perceptual
    with torch.no_grad():
        baseline_err=base.clamp(0,1)-gt
        ev=restored.clamp(0,1)-gt
        metrics=dict(loss=loss.detach(),psnr_base=mean(baseline_err.square(),fg),
                     psnr=mean(ev.square(),fg),hf_base=mean(high(baseline_err).abs(),fg),
                     hf=mean(high(ev).abs(),fg),outside=mean(change.abs(),bg),
                     change=mean(change.abs(),fg),gate=g.mean(),gain_loss=lg)
        if lpips is not None and not negative:
            metrics['lpips']=perceptual.detach()
            metrics['lpips_base']=perceptual_distance(lpips,base,gt)
    return loss,metrics,(err,base-gt,fg,obs['box'],obs['t'])


def temporal_errors(prev,cur):
    # Compare residuals at identical *full-frame* pixels, not ROI-relative pixels.
    # This is the error of temporal differences vs GT, not optical-flow t-LPIPS.
    if prev is None or prev[-1]+1!=cur[-1]:
        return None
    x=max(prev[3][0],cur[3][0])
    y=max(prev[3][1],cur[3][1])
    r=min(prev[3][2],cur[3][2])
    b=min(prev[3][3],cur[3][3])
    if x>=r or y>=b:
        return None
    def overlap(entry):
        x0,y0=entry[3][:2]
        return [v[:,:,y-y0:b-y0,x-x0:r-x0] for v in entry[:3]]
    a,a0,u=overlap(prev)
    c,c0,v=overlap(cur)
    if not (u*v).any():
        return None
    return mean((a-c).abs(),u*v),mean((a0-c0).abs(),u*v)


def clip_objective(adapter,tail,sample,negative=False,supervise_gain=True,lpips=None,strength=1.):
    frames=sample['frames']
    proposal=adapter(sample['ref'],frames)
    losses,temporal,base_t,statistics=[],[],[],[]
    prev=None
    for obs,(delta,g) in zip(frames,proposal):
        loss,stat,record=frame_loss(tail,obs,delta*strength,g,negative,supervise_gain,lpips)
        losses.append(loss)
        statistics.append(stat)
        pair=temporal_errors(prev,record)
        if pair is not None:
            temporal.append(pair[0])
            base_t.append(pair[1])
        prev=record
    m={key:torch.stack([row[key] for row in statistics]).mean() for key in statistics[0]}
    loss=torch.stack(losses).mean()
    if temporal:
        m['temporal']=torch.stack(temporal).mean()
        m['temporal_base']=torch.stack(base_t).mean()
        loss=loss+.15*m['temporal']
    m['loss']=loss.detach()
    summary={k:float(v.detach()) for k,v in m.items()}
    for k in ('psnr','psnr_base'):
        summary[k]=psnr(summary[k])
    return loss,summary
