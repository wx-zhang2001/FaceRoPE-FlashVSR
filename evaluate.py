"""Compare aligned full-frame RGB PNG sequences, optionally with masks. CPU only."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


def images(path):
    files=sorted(Path(path).glob('*.png'))
    if not files:
        raise ValueError(f'No PNG files in {path}')
    return files


def compare(target,base,pred,masks=None):
    paths=[images(path) for path in (target,base,pred)]
    if masks:
        paths.append(images(masks))
    if any([x.name for x in seq]!=[x.name for x in paths[0]] for seq in paths[1:]):
        raise ValueError('Sequences must have identical frame names and counts')
    totals={}
    def add(name,v,mask=None):
        if mask is not None:
            v=v[mask]
        if v.size:
            total,n=totals.get(name,(0.,0))
            totals[name]=total+float(np.sum(v,dtype=np.float64)),n+v.size
    last=None
    for files in zip(*paths):
        gt,a,b=[np.asarray(Image.open(f).convert('RGB'),dtype='f')/255 for f in files[:3]]
        if gt.shape!=a.shape or gt.shape!=b.shape:
            raise ValueError(f'Unaligned frames at {files[0].name}')
        mask=np.asarray(Image.open(files[3]).convert('L'))>=128 if masks else None
        if masks and mask.shape!=gt.shape[:2]:
            raise ValueError('Invalid mask size')
        errors=[a-gt,b-gt]
        for i,name in enumerate(['base','guided']):
            err=errors[i]
            add(name+'_full_mse',err**2)
            add(name+'_full_mae',abs(err))
            if masks:
                add(name+'_face_mse',err**2,mask)
                add(name+'_face_hf_mae',abs(err-uniform_filter(err,size=(5,5,1))),mask)
            if last is not None:
                add(name+'_full_temporal_mae',abs(err-last[i]))
        last=errors
        if masks:
            add('background_change_mae',abs(a-b),~mask)
        add('full_change_mae',abs(a-b))
    stats={k:v/max(1,n) for k,(v,n) in totals.items()}
    for k,v in list(stats.items()):
        if k.endswith('_mse'):
            stats[k[:-3]+'psnr']=float(-10*np.log10(max(1.e-12,v)))
    stats['frames']=len(paths[0])
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('target','base','pred','masks','out'):
        p.add_argument('--'+k,type=Path,required=k not in ('masks','out'))
    a=p.parse_args()
    result=json.dumps(compare(a.target,a.base,a.pred,a.masks),indent=2)
    if a.out:
        a.out.parent.mkdir(exist_ok=True,parents=True)
        a.out.write_text(result+'\n')
    print(result)
