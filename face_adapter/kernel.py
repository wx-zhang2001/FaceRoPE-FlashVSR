"""Shared numerical kernel for PyTorch autograd and NumPy reference checks.

Rows correspond to visible 2x2 target cells. The 3D mean-face basis and axis
allocation follow FACE_RoPE in face-vsr-main/diffsynth/models/face_rope.py.
"""
import math
import numpy as np


def init_parameters(seed=2026, channels=128, dim=96, rank=8):
    rng=np.random.default_rng(seed)
    def mat(n,m,scale=1.):
        return (rng.normal(size=(n,m))*scale/math.sqrt(n)).astype('f')
    return dict(q=mat(3*channels,dim), k=mat(16,dim),
                v=mat(16,dim), fusion=mat(dim,dim), mod=mat(dim,dim),
                coeff=mat(dim,3*rank,.6), basis=mat(rank,channels,.35),
                hidden=mat(2*dim+2,32), score=mat(32,1,.2),
                bias=np.array([-.5],dtype='f'), log_scale=np.full(3,np.log(16.),dtype='f'))


def constants(head_dim=24):
    if head_dim%2 or head_dim<6:
        raise ValueError("Expected an even head width >= 6")
    pair_count=head_dim//2
    sizes=[pair_count//3+int(i<pair_count%3) for i in range(3)]
    axes=np.repeat(np.arange(3,dtype=np.int64),sizes)
    freq=np.concatenate([1.e4**(-np.arange(s)/s) for s in sizes]).astype('f')
    ac=np.array([[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype='f')*.5
    return dict(axes=axes, freq=freq, ac=ac)


def rotate(x, pos, p, c, xp):
    # x [N,heads,d], pos [N,3]. A shared translation cancels in the dot product.
    ax=c['axes']
    phase=pos[:,ax]*xp.exp(p['log_scale'])[ax]*c['freq']
    cs,sn=xp.cos(phase)[:,None,:],xp.sin(phase)[:,None,:]
    a,b=x[...,::2],x[...,1::2]
    return xp.stack([a*cs-b*sn,a*sn+b*cs],-1).reshape(x.shape)


def rms(x,xp):
    return xp.sqrt((x*x).mean(-1,keepdims=True)+1.e-6) if xp is np else xp.sqrt((x*x).mean(-1,keepdim=True)+1.e-6)


def bank(ref,p,c,xp,heads=4,rope=True):
    n=len(ref['pos'])
    k=(ref['key'] @ p['k']).reshape(n,heads,-1)
    k=k/rms(k,xp)
    if rope:
        k=rotate(k,ref['pos'],p,c,xp)
    # V never receives absolute coordinates, identity vectors or low-frequency RGB.
    return k,xp.tanh(ref['value'] @ p['v'])


def retrieve(features, xyz, neighbors, distance, trust, kv, p, c, xp, rope=True, gain=True):
    """features [M,3*C] from the center and x/y differences, kv local to a single identity."""
    keys,values=kv
    h,d=keys.shape[1:]
    m=len(features)
    q=(features @ p['q']).reshape(m,h,d)
    q=q/rms(q,xp)
    rq=rotate(q,xyz,p,c,xp) if rope else q
    scores=(rq[:,None,:,:]*keys[neighbors]).sum(-1)/math.sqrt(d)
    scores=scores-(distance[...,None]/.055)**2
    scores=xp.where(distance[...,None] < .10, scores, -1.e4)
    if xp is np:
        att=np.exp(scores-scores.max(1,keepdims=True))
        att=att/att.sum(1,keepdims=True)
    else:
        att=xp.softmax(scores,dim=1)
    values=values[neighbors].reshape(m,-1,h,d)
    v=(att[...,None]*values).sum(1).reshape(m,h*d)
    q=q.reshape(m,h*d)
    # A content-only shortcut cannot generate new texture when the reference V is zero.
    z=xp.tanh(v@p['fusion'])*(1.+.5*xp.tanh(q@p['mod']))
    coeff=xp.tanh(z@p['coeff']).reshape(m,3,-1)
    detail=coeff@p['basis']
    if gain:
        inputs=xp.concatenate([q,v,trust[:,None],distance[:,:1]],1) if xp is np else xp.cat([q,v,trust[:,None],distance[:,:1]],1)
        logits=xp.tanh(inputs@p['hidden'])@p['score']+p['bias']
        g=.5+.5*xp.tanh(logits*.5)
    else:
        g=trust[:,None]*0.+1.
    return detail,g


def synthesize(detail,ac):
    # For each channel produce four residuals in TL,TR,BL,BR order.
    return ac.swapaxes(0,1) @ detail


def context(f,indices,xp):
    h,w,c=f.shape
    x=f.reshape(-1,c)
    mid=x[indices]
    dx=x[indices+1]-x[indices-1]
    dy=x[indices+w]-x[indices-w]
    pack=xp.concatenate([mid,dx,dy],1) if xp is np else xp.cat([mid,dx,dy],1)
    return pack/rms(pack,xp),rms(mid,xp)


def frame(f,obs,kv,p,c,xp,rope=True,gain=True,chunk=2048):
    ids=obs['indices']
    keys,values=kv
    vals=(values*obs['bands'][None,:,None]).sum(1)
    parts=[]
    for i in range(0,len(ids),chunk):
        sl=slice(i,i+chunk)
        features,scale=context(f,ids[sl],xp)
        detail,gate=retrieve(features,obs['xyz'][sl],obs['neighbors'][sl],
                             obs['distance'][sl],obs['trust'][sl],(keys,vals),p,c,xp,rope,gain)
        parts.append((detail*scale[:,None,:]*obs['trust'][sl,None,None],gate))
    concat=np.concatenate if xp is np else xp.cat
    return tuple(concat(list(group),0) for group in zip(*parts))


def pixel_indices(ids,width):
    """Linear full-resolution pixel addresses from half-resolution cell IDs."""
    origin=(ids//(width//2))*(2*width)+2*(ids%(width//2))
    return [origin,origin+1,origin+width,origin+width+1]
