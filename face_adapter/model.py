"""Sparse decoder adapter. Production code uses the same math as the CPU reference."""
import torch
from torch import nn
from . import kernel


def tensors(mapping,device='cpu'):
    result={}
    for k,v in mapping.items():
        if isinstance(v,(int,float,str,tuple,list)):
            result[k]=v
        else:
            t=torch.as_tensor(v,device=device)
            if k in ('indices','neighbors'):
                t=t.long()
            result[k]=t
    return result


class FaceAdapter(nn.Module):
    def __init__(self,channels=128,dim=96,heads=4,rank=8,rope=True,gain=True,
                 temporal=.20,unconstrained=False,seed=2026):
        super().__init__()
        if dim%heads or not 0<=temporal<1:
            raise ValueError('Invalid head count or temporal weight')
        self.cfg=dict(channels=channels,dim=dim,heads=heads,rank=rank,rope=rope,
                      gain=gain,temporal=temporal,unconstrained=unconstrained,seed=seed)
        params=kernel.init_parameters(seed,channels,dim,rank)
        self.p=nn.ParameterDict({k:nn.Parameter(torch.from_numpy(v)) for k,v in params.items()})
        if not rope:
            self.p['log_scale'].requires_grad_(False)
        if not gain:
            for k in ('hidden','bias','score'):
                self.p[k].requires_grad_(False)
        for name,value in kernel.constants(dim//heads).items():
            self.register_buffer(name,torch.from_numpy(value),persistent=False)
        if unconstrained:
            # Same parameter count, three directions in a random 4-dimensional space.
            gen=torch.Generator().manual_seed(seed)
            self.ac.copy_(torch.linalg.qr(torch.randn(4,3,generator=gen)).Q.T)

    @property
    def constants(self):
        return dict(axes=self.axes, freq=self.freq, ac=self.ac)

    def encode(self,ref):
        return kernel.bank(ref,self.p,self.constants,torch,self.cfg['heads'],self.cfg['rope'])

    def predict(self,feat,obs,bank,history=None):
        detail,gate=kernel.frame(feat.float(),obs,bank,self.p,self.constants,torch,
                                 self.cfg['rope'],self.cfg['gain'])
        # Stabilize confidence at the same canonical anchor, never mix old appearance.
        anchor=obs['neighbors'][:,0]
        if history is not None and self.cfg['temporal']:
            past=history[anchor,None]
            gate=torch.where(past>=0,gate+(past-gate)*self.cfg['temporal'],gate)
        with torch.no_grad():
            count=gate.new_zeros(len(bank[0]))
            acc=count.clone()
            acc.index_add_(0,anchor,gate.detach().flatten())
            count.index_add_(0,anchor,torch.ones_like(gate[:,0]))
            history=torch.where(count>0,acc/count.clamp_min(1),-1.)
        return kernel.synthesize(detail,self.ac),gate,history

    def forward(self,ref,observations):
        bank=self.encode(ref)
        outputs=[]
        history=None
        last=-2
        for obs in observations:
            if obs['t']!=last+1:
                history=None
            delta,gate,history=self.predict(obs['feat'],obs,bank,history)
            outputs.append((delta,gate))
            last=obs['t']
        return outputs


def insert(feature,ids,delta):
    """Out-of-place differentiable insertion into a single [1,C,H,W] training tile."""
    b,c,h,w=feature.shape
    if b!=1:
        raise ValueError('Expected a single decoder tile')
    addr=torch.stack(kernel.pixel_indices(ids,w),-1).reshape(-1)
    x=feature[0].permute(1,2,0).reshape(-1,c)
    x=x.index_add(0,addr,delta.reshape(-1,c).to(x.dtype))
    return x.reshape(h,w,c).permute(2,0,1).unsqueeze(0)


def write_live(x,obs,update):
    """Only touch addressed elements. x is a new, non-recurrent TGrow output [C,H,W]."""
    ids=obs['indices']
    x0,y0,x1,y1=obs['box']
    cell_w=(x1-x0)//2
    row=y0+2*(ids//cell_w)
    col=x0+2*(ids%cell_w)
    for j in range(4):
        a,b=row+j//2,col+j%2
        x[:,a,b]=(x[:,a,b].float()+update[:,j,:].T).to(x.dtype)


def load_adapter(path,device='cpu'):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    if ckpt.get('format')!='face-rope-flash-v1':
        raise ValueError('Expected a FlashVSR+ FaceAdapter checkpoint, not a TIGER checkpoint')
    model=FaceAdapter(**ckpt['architecture'])
    model.load_state_dict(ckpt['adapter'],strict=True)
    return model.to(device).eval(),ckpt
