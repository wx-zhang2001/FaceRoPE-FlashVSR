from pathlib import Path
import hashlib
import os
from .planning import save_json as write_json
import torch
from scipy.spatial import cKDTree
from .flash import tail_net,fingerprint
from .model import tensors

FORMAT='face-rope-flash-v1'


def atomic_save(obj,path):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+f'.tmp_{os.getpid()}')
    try:
        torch.save(obj,tmp)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def identity_hash(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def write_tail(root,tail):
    path=Path(root)/'tail.pt'
    sig=fingerprint(tail)
    if path.exists():
        if torch.load(path,map_location='cpu',weights_only=True)['signature']!=sig:
            raise ValueError('Incompatible frozen decoder in existing cache')
    else:
        atomic_save(dict(signature=sig,channels=tail[0].in_channels,
            weights={k:w.detach().float().cpu() for k,w in tail.state_dict().items()}),path)
    return sig


def load_tail(root,device):
    obj=torch.load(Path(root)/'tail.pt',map_location='cpu',weights_only=True)
    tail=tail_net(obj['channels'])
    tail.load_state_dict(obj['weights'],strict=True)
    if fingerprint(tail)!=obj['signature']:
        raise ValueError('Corrupt tail cache')
    return tail.eval().requires_grad_(False).to(device),obj['signature']


def paths(root,split):
    files=sorted((Path(root)/split).glob('*.pt'))
    if not files:
        raise FileNotFoundError(f'No {split} samples in {root}. Run prepare_data.py for this split.')
    return files


def read(path,signature):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if obj['format']!=FORMAT or obj['signature']!=signature or not obj['frames']:
        raise ValueError(f'Incompatible or empty cache file {path}')
    if 'identity' in obj and not Path(path).name.startswith(obj['identity']+'_'):
        raise ValueError('Cache identity does not match filename')
    return obj


def move(sample,device):
    return dict(ref=tensors(sample['ref'],device),
                frames=[tensors(f,device) for f in sample['frames']])


def wrong_reference(sample,other):
    """Test retrieval under a wrong reference, bypassing the external ID filter.
    Recompute reference neighbors. Keep original query geometry to isolate the reader.
    """
    if sample['identity']==other['identity']:
        raise ValueError('Negative control must use a different identity')
    tree=cKDTree(other['ref']['pos'].numpy())
    frames=[]
    for old in sample['frames']:
        d,i=tree.query(old['xyz'].numpy(),k=list(range(1,old['neighbors'].shape[1]+1)))
        trust=old['trust']*torch.from_numpy((d[:,0]<.10).astype('f'))
        ratio=(float(old['mask'].sum())/max(1.,other['ref']['area']))**.5
        bands=(torch.tensor([1.2,2.4,4.8])*ratio-.2).clamp(0,1)
        frames.append(dict(old,bands=bands,distance=torch.from_numpy(d.astype('f')),
                           neighbors=torch.from_numpy(i).long(),trust=trust))
    return dict(sample,ref=other['ref'],frames=frames)


def negative_for(sample,files,start,signature):
    for j in range(len(files)):
        candidate=files[(start+j)%len(files)]
        # Filenames start with the SHA256 of identity. Also check file contents.
        if candidate.name.startswith(sample['identity']+'_'):
            continue
        other=read(candidate,signature)
        if other['identity']!=sample['identity']:
            return wrong_reference(sample,other)
    raise ValueError('Wrong-reference controls require at least two identities')
