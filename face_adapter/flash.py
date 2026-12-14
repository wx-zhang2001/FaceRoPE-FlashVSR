"""Bridge to OpenImagingLab/FlashVSR_Plus, pinned to the public Turbo API.
No monkey patching, replacement of DiT layers, or RGB compositing.
"""
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
from torch import nn
from .model import tensors,write_live

REVISION='b515ffc6dba57fdc9ad84c66cadd87d05f27590a'


def find_tap(module):
    layers=list(module.decoder)
    matches=[i for i,l in enumerate(layers) if type(l).__name__=='TGrow']
    if not matches:
        raise RuntimeError('Expected the Turbo TCDecoder with TGrow')
    i=matches[-1]
    up,tap=layers[i-1],layers[i]
    rest=layers[i+1:]
    if not (isinstance(up,nn.Upsample) and up.mode=='nearest' and up.scale_factor==2
            and tap.conv.kernel_size==(1,1) and tap.stride==2 and module.frames_to_trim==3):
        raise RuntimeError('Incompatible TCDecoder spatial/temporal schedule')
    if len(rest)!=5 or not all(isinstance(rest[i],nn.Conv2d) and rest[i].kernel_size==(3,3)
            and rest[i].padding==(1,1) and rest[i].stride==(1,1) for i in (0,2,4)) or not all(
            isinstance(rest[i],nn.ReLU) for i in (1,3)):
        raise RuntimeError('Unexpected tail. Refusing to assume a 3-pixel receptive radius')
    return tap,nn.Sequential(*rest)


def tail_net(channels=128):
    return nn.Sequential(nn.Conv2d(channels,channels,3,1,1,bias=False),nn.ReLU(),
                         nn.Conv2d(channels,channels,3,1,1,bias=False),nn.ReLU(),
                         nn.Conv2d(channels,3,3,1,1))


def fingerprint(tail):
    digest=hashlib.sha256()
    for name,w in tail.state_dict().items():
        digest.update(name.encode())
        digest.update(w.detach().cpu().float().contiguous().numpy().tobytes())
    return digest.hexdigest()


def capture_cell(x,obs):
    l,t,r,b=obs['box']
    tile=x[:,t:b,l:r]
    low=tile[:,::2,::2]
    if not all(torch.equal(low,tile[:,dy::2,dx::2]) for dy,dx in [(0,1),(1,0),(1,1)]):
        raise RuntimeError('TGrow features violate the expected nearest-copy constraint')
    return low.permute(1,2,0).to('cpu').contiguous().clone()


class Injection:
    """One hook per video. Serial decoding prevents auto-OOM retries from replaying frames."""
    def __init__(self,banks=None,adapter=None,strength=1.,capture=False):
        self.capture=capture
        self.banks=banks or []
        self.adapter=adapter
        self.strength=strength
        self.counter=-3  # the first three raw decoded frames are trimmed only once
        self.source=0
        self.records={}
        self.history={}
        self.cached=[]
        self.hits=0

    def push(self,items):
        self.records[self.source]=items
        self.source+=1

    def __call__(self,module,args,out):
        if out.ndim!=4:
            raise RuntimeError('TGrow output must be NCHW')
        for x in out:
            t=self.counter
            self.counter+=1
            if t<0 or t>=self.source:
                continue
            items=self.records.pop(t)
            for obs in items:
                self.hits+=1
                if self.capture:
                    obs=tensors(obs)
                    obs['feat']=capture_cell(x,obs)
                    self.cached.append(obs)
                elif self.adapter is not None and self.strength!=0:
                    obs=tensors(obs,x.device)
                    p=obs['person']
                    left,top,right,bottom=obs['box']
                    f=x[:,top:bottom:2,left:right:2].permute(1,2,0).float()
                    last,history=self.history.get(p,(-2,None))
                    delta,g,history=self.adapter.predict(f,obs,self.banks[p],history if last+1==t else None)
                    self.history[p]=t,history
                    write_live(x,obs,delta*g[:,:,None]*self.strength)
        return out

    def finish(self):
        if self.records or self.counter<self.source:
            raise RuntimeError(f'Decoder timing mismatch: {self.counter=} {self.source=} pending={len(self.records)}')


class Sink:
    def __init__(self,visitor,height,width):
        self.visitor=visitor
        self.h,self.w=height,width
        self.count=0

    def append(self,chunk):
        if self.visitor is not None:
            # FlashVSR+ writer API uses B,C,T,H,W in [-1,1].
            for frame in chunk[0,:,:,:self.h,:self.w].unbind(1):
                rgb=frame.float().add(1).mul(127.5).round().clamp_(0,255).byte()
                self.visitor(rgb.permute(1,2,0).contiguous().cpu().numpy())
        self.count+=chunk.shape[2]


class Flash:
    def __init__(self,root,device,seed=2026,decode_every=4):
        root=Path(root).expanduser().resolve()
        if not (root/'inference/decoders/tiny_model.py').is_file():
            raise ValueError('--flash-root must be a checkout of OpenImagingLab/FlashVSR_Plus')
        if torch.device(device).type!='cuda':
            raise ValueError('Full FlashVSR+ extraction/inference requires CUDA')
        torch.cuda.set_device(torch.device(device))
        sys.path.insert(0,str(root))
        import inference
        if Path(inference.__file__).resolve().parent != (root/'inference').resolve():
            raise RuntimeError('A different package called inference is already imported')
        from inference.preprocessing import TemporalVideoStream
        self.stream_cls=TemporalVideoStream
        self.device=device
        config=inference.stream_config_for_mode('turbo',device=str(device),seed=seed,
              tiny_decoder_mode='serial',decode_every=decode_every,temporal_compression=4,color_correction=False)
        self.pipeline=inference.build_inference_pipeline(config,inference.model_paths_for_mode(root,'turbo'))
        bundle=self.pipeline.bundle
        for module in (bundle.denoiser,bundle.decoder.module):
            module.eval().requires_grad_(False)
        self.tap,self.tail=find_tap(bundle.decoder.module)
        if self.tap.conv.in_channels!=128:
            raise ValueError('Expected 128 channels at final TGrow')
        self.signature=fingerprint(self.tail)

    @torch.inference_mode()
    def run(self,frames,size,geometry=None,refs=(),adapter=None,strength=1.,capture=False,
            output=None,threshold=.32,margin=.06,trust_single=False):
        h,w=size
        ph,pw=(-h)%128,(-w)%128
        banks=[] if adapter is None else [adapter.encode(tensors(r['ref'],self.device)) for r in refs]
        hook=Injection(banks,adapter,strength,capture)
        sink=Sink(output,h,w)

        active=bool(capture or (banks and strength))

        def chunks():
            for i,image in enumerate(frames):
                frame=np.asarray(image)
                if frame.shape!=(h,w,3) or frame.dtype!=np.uint8:
                    raise ValueError('All frames must be uint8 RGB in target coordinates')
                obs=geometry.frame(frame,refs,i,threshold,margin,trust_single) if refs and geometry else []
                if active:
                    hook.push(obs)
                # Preserve the complete FOV. Padding is discarded by Sink.
                if ph or pw:
                    frame=np.pad(frame,((0,ph),(0,pw),(0,0)),mode='edge')
                x=torch.from_numpy(np.array(frame,copy=True)).permute(2,0,1).float()/127.5-1.
                yield x[None,:,None,:,:]

        stream=self.stream_cls(chunks(),4,4)
        handle=self.tap.register_forward_hook(hook) if active else None
        try:
            self.pipeline.runner.run(stream,None,segment_writer=sink)
            if handle is not None:
                hook.finish()
            if sink.count!=stream.source_frames:
                raise RuntimeError(f'Output timeline mismatch {sink.count} vs {stream.source_frames}')
            return hook
        finally:
            if handle is not None:
                handle.remove()
            stream.close()
