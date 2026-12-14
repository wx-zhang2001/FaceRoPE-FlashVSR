"""Small synthetic fixture for training/checkpoint/test CI with only PyTorch and SciPy."""
import argparse
from pathlib import Path
import torch
from face_adapter import cache
from face_adapter.fixtures import fixture
from face_adapter.flash import tail_net
from face_adapter.model import tensors


def generate(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(3)
    tail=tail_net(16)
    with torch.no_grad():
        tail[-1].bias.fill_(.5)
    sig=cache.write_tail(root,tail)
    cache.write_json(root/'cache.json',dict(synthetic=True,fixture='random-16ch-tail',seed=3))
    for i,split in enumerate(['train']*8+['val','test','test']):
        ref,obs=fixture(i+7,channels=16)
        frames=[]
        for j in range(3):
            f=tensors(obs)
            f['t']=j
            f['feat']=f['feat']+torch.randn_like(f['feat'])*.01
            f['target']=f['target']//4+96
            frames.append(f)
        identity=cache.identity_hash(i)
        cache.atomic_save(dict(format=cache.FORMAT,signature=sig,ref=tensors(ref),frames=frames,
             identity=identity,frame_count=3),root/split/(identity+'_fixture.pt'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True)
    generate(p.parse_args().cache)
