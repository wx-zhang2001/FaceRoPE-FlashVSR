"""Train only the FACE_RoPE detail adapter on cached frozen FlashVSR+ features."""
import argparse
import json
import math
import hashlib
import time
import os
import random
from contextlib import nullcontext
from pathlib import Path
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch import distributed as dist
from face_adapter import cache
from face_adapter.planning import Schedule
from face_adapter.model import FaceAdapter
from face_adapter.objective import clip_objective


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--max-steps',type=int,default=5000)
    p.add_argument('--save-every',type=int,default=250)
    p.add_argument('--val-every',type=int,default=250)
    p.add_argument('--val-count',type=int,default=12)
    p.add_argument('--grad-accum',type=int,default=1)
    p.add_argument('--frames-per-step',type=int,default=3)
    p.add_argument('--negative-prob',type=float,default=.1)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--rank',type=int,default=8,help='Rank of the per-cell channel projection')
    p.add_argument('--no-rope',action='store_true')
    p.add_argument('--no-gain',action='store_true')
    p.add_argument('--unconstrained',action='store_true',help='Replace zero-mean bases by random orthogonal directions')
    p.add_argument('--temporal',type=float,default=.20)
    p.add_argument('--lpips',action='store_true',help='Optional frozen AlexNet perceptual loss')
    a=p.parse_args()
    if a.val_every<0 or not 0<a.lr<1 or not 0<=a.temporal<1 or min(a.frames_per_step,a.grad_accum,a.rank,a.max_steps,a.save_every,a.val_count)<1 or not 0<=a.negative_prob<=1:
        p.error('Invalid training options')
    return a


def main():
    a=arguments()
    world=int(os.getenv('WORLD_SIZE','1'))
    rank=int(os.getenv('RANK','0'))
    local=int(os.getenv('LOCAL_RANK','0'))
    dev=torch.device(a.device)
    if dev.type=='cuda':
        dev=torch.device('cuda',local if world>1 or dev.index is None else dev.index)
        torch.cuda.set_device(dev)
    if world>1:
        dist.init_process_group('nccl' if dev.type=='cuda' else 'gloo')
    try:
        train(a,dev,world,rank)
    finally:
        if world>1:
            dist.destroy_process_group()


def train(a,dev,world,rank):
    torch.manual_seed(a.seed)
    train_files=cache.paths(a.cache,'train')
    validation=cache.paths(a.cache,'val') if a.val_every>0 else []
    val_files=random.Random(a.seed).sample(validation,min(a.val_count,len(validation)))
    schedule=Schedule(len(train_files),a.seed,world,rank)
    inventory=hashlib.sha256('\n'.join(f.name for f in train_files+val_files).encode()).hexdigest()
    if world>1:
        inventories=[None]*world
        dist.all_gather_object(inventories,inventory)
        if len(set(inventories))!=1:
            raise RuntimeError('All ranks need the same fixed cache snapshot')
    ids={f.name.split('_')[0] for f in train_files}
    if ids.intersection(f.name.split('_')[0] for f in validation):
        raise RuntimeError('Found a shared train/validation identity')
    if len(ids)<2 and a.negative_prob:
        raise ValueError('Use --negative-prob 0 for a one-identity smoke run')
    tail,sig=cache.load_tail(a.cache,dev)
    model=FaceAdapter(channels=tail[0].in_channels,rank=a.rank,rope=not a.no_rope,
        gain=not a.no_gain,temporal=a.temporal,unconstrained=a.unconstrained,seed=a.seed).to(dev)
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=a.lr,weight_decay=.01)
    options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    metadata=json.loads((a.cache/'cache.json').read_text())
    step,best=0,float('inf')
    contract=dict(world=world,inventory=inventory,grad_accum=a.grad_accum,
                  frames=a.frames_per_step,negative=a.negative_prob,lr=a.lr,lpips=a.lpips)
    if a.resume:
        state=torch.load(a.resume,map_location='cpu',weights_only=True)
        if (state.get('format')!=cache.FORMAT or state['signature']!=sig or
            state['architecture']!=model.cfg or state['extraction']!=metadata or state.get('schedule')!=contract):
            raise ValueError('Resume requires the same model, cache, training options, world size and decoder')
        model.load_state_dict(state['adapter'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step,best=state['step'],state['best']
        if step>=a.max_steps:
            raise ValueError('Set --max-steps above resumed step')
    if rank==0:
        if not a.resume and a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Choose a new --out folder or pass --resume')
        a.out.mkdir(parents=True,exist_ok=True)
        cache.write_json(a.out/'config.json',dict(options=options,model=model.cfg,extraction=metadata,schedule=contract))
        print('trainable parameters:',sum(p.numel() for p in trainable),'world:',world,'device:',dev)
    if world>1:
        dist.barrier()
    network=DDP(model,broadcast_buffers=False,device_ids=[dev.index] if dev.type=='cuda' else None) if world>1 else model
    perceptual=None
    if a.lpips:
        import lpips
        perceptual=lpips.LPIPS(net='alex').eval().requires_grad_(False).to(dev)

    def save(name):
        cache.atomic_save(dict(format=cache.FORMAT,step=step,best=best,signature=sig,
           adapter=model.state_dict(),architecture=model.cfg,extraction=metadata,
           optimizer=optimizer.state_dict(),options=options,schedule=contract),a.out/name)

    while step<a.max_steps:
        start_time=time.perf_counter()
        if dev.type=='cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        network.train()
        optimizer.zero_grad(set_to_none=True)
        total=gate=negative=0.
        observations=0
        for micro in range(a.grad_accum):
            rng=random.Random(a.seed+((step*a.grad_accum+micro)*world+rank)*104729)
            sample=cache.read(train_files[schedule.at(step*a.grad_accum+micro)],sig)
            n=len(sample['frames'])
            start=rng.randint(0,max(0,n-a.frames_per_step))
            sample['frames']=sample['frames'][start:start+a.frames_per_step]
            wrong=rng.random()<a.negative_prob
            if wrong:
                sample=cache.negative_for(sample,train_files,rng.randrange(len(train_files)),sig)
            sync=network.no_sync() if world>1 and micro+1<a.grad_accum else nullcontext()
            with sync:
                loss,stat=clip_objective(network,tail,cache.move(sample,dev),negative=wrong,
                      supervise_gain=model.cfg['gain'],lpips=perceptual)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at {step}')
                (loss/a.grad_accum).backward()
            total+=stat['loss']/a.grad_accum
            gate+=stat['gate']/a.grad_accum
            negative+=wrong/a.grad_accum
            observations+=len(sample['frames'])
        if any(p.grad is not None for p in tail.parameters()):
            raise RuntimeError('Unexpected frozen decoder gradient')
        norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        if not a.no_rope and model.p['log_scale'].grad is None:
            raise RuntimeError('FACE_RoPE not connected to loss')
        rope_grad=float(model.p['log_scale'].grad.abs().sum()) if not a.no_rope else 0.
        optimizer.step()
        step+=1
        avg=torch.tensor([total,gate,negative,observations],device=dev)
        if world>1:
            dist.all_reduce(avg)
        avg=avg.tolist()
        duration=time.perf_counter()-start_time
        peak=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else 0.
        perf=torch.tensor([duration,peak],device=dev)
        if world>1:
            dist.all_reduce(perf,op=dist.ReduceOp.MAX)
        duration,peak=perf.tolist()
        row=dict(step=step,train_loss=avg[0]/world,gate=avg[1]/world,negative_fraction=avg[2]/world,
                 valid_frames=int(avg[3]),grad_norm=float(norm),rope_grad_l1=rope_grad,
                 clips_per_step=world*a.grad_accum,step_seconds=duration,peak_train_mib=peak)
        validating=bool(val_files and (step%a.val_every==0 or step==a.max_steps))
        if validating:
            model.eval()
            scores=torch.zeros(3,device=dev,dtype=torch.float64)
            with torch.no_grad():
                for path in val_files[rank::world]:
                    sample=cache.read(path,sig)
                    _,m=clip_objective(model,tail,cache.move(sample,dev),supervise_gain=False)
                    scores+=scores.new_tensor([m['hf'],m['hf_base'],1])
            if world>1:
                dist.all_reduce(scores)
            hf,baseline,count=scores.tolist()
            value=hf/count
            if not math.isfinite(value) or count!=len(val_files):
                raise FloatingPointError('Invalid validation results')
            row.update(val_hf_mae=value,val_base_hf_mae=baseline/count,val_clips=int(count))
            if value<best:
                best=value
                if rank==0:
                    save('best.pt')
        if rank==0:
            if step%a.save_every==0 or step==a.max_steps:
                save(f'step-{step:06d}.pt')
                save('last.pt')
            print(json.dumps(row),flush=True)
            with (a.out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
        if world>1 and validating:
            dist.barrier()


if __name__=='__main__':
    main()
