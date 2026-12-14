"""Deterministic synthetic geometry. Only for software validation."""
import numpy as np
from .surface import make_reference,match_surface,build_tree


def fixture(seed=3,side=48,channels=128):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[-1:1:complex(side),-1:1:complex(side)].astype('f')
    mask=(x*x+y*y<.91).astype('f')
    xyz=np.stack([x,y,.35-.2*x*x-.18*y*y],-1)*mask[...,None]
    image=rng.integers(0,256,(side,side,3),dtype=np.uint8)
    # Denser photo than target, giving several visible keys per query.
    yr,xr=np.mgrid[-1:1:complex(2*side),-1:1:complex(2*side)].astype('f')
    mr=(xr*xr+yr*yr<.91).astype('f')
    coords=np.stack([xr,yr,.35-.2*xr*xr-.18*yr*yr],-1)*mr[...,None]
    photo=rng.integers(0,256,(side*2,side*2,3),dtype=np.uint8)
    ref=make_reference(photo,coords,mr)
    obs=match_surface(xyz,mask,ref,build_tree(ref))
    obs.update(person=0,box=(0,0,side,side),t=0)
    obs['feat']=rng.normal(size=(side//2,side//2,channels)).astype('f')*.25
    obs['target']=image.transpose(2,0,1).copy()
    return ref,obs
