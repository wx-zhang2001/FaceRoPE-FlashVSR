"""Paired test of the adapter and baseline on exactly the same frozen features."""
import argparse
import json
import csv
from pathlib import Path
from statistics import fmean
import torch
from face_adapter import cache
from face_adapter.model import load_adapter
from face_adapter.surface import support_stats
from face_adapter.objective import clip_objective


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['train','val','test'],default='test')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--wrong-reference',action='store_true')
    p.add_argument('--lpips',action='store_true')
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.limit<0 or not 0<=a.strength<=2:
        p.error('Invalid limit or adapter strength')
    files=cache.paths(a.cache,a.split)
    model,state=load_adapter(a.checkpoint,a.device)
    tail,sig=cache.load_tail(a.cache,a.device)
    if json.loads((a.cache/'cache.json').read_text())!=state['extraction']:
        raise ValueError('Checkpoint and test cache used different extraction settings')
    if sig!=state['signature']:
        raise ValueError('Cache and adapter use different frozen tails')
    if a.split=='test':
        known={f.name.split('_')[0] for split in ('train','val') for f in (a.cache/split).glob('*.pt')}
        if any(f.name.split('_')[0] in known for f in files):
            raise ValueError('Test identities overlap another split')
    perceptual=None
    if a.lpips:
        import lpips
        perceptual=lpips.LPIPS(net='alex').eval().requires_grad_(False).to(a.device)
    a.out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for j,path in enumerate(files[:a.limit or None]):
        obj=cache.read(path,sig)
        if a.wrong_reference:
            obj=cache.negative_for(obj,files,j+1,sig)
        _,stats=clip_objective(model,tail,cache.move(obj,a.device),supervise_gain=False,
                               lpips=perceptual,strength=a.strength)
        rows.append(dict(clip=path.stem,valid_frames=len(obj['frames']),total_frames=obj['frame_count'],**stats,**support_stats(obj['frames'])))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (a.out/'per_clip.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary={k:fmean(row[k] for row in rows if k in row) for k in fields[3:]}
    summary.update(clips=len(rows),split=a.split,wrong_reference=a.wrong_reference,strength=a.strength,
        coverage_in_cached_clips=sum(r['valid_frames'] for r in rows)/sum(r['total_frames'] for r in rows),
        improved_fraction=fmean(r['hf']<r['hf_base'] for r in rows),
        checkpoint_step=state['step'],channels=tail[0].in_channels)
    cache.write_json(a.out/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
