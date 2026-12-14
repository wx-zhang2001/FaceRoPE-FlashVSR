"""Test actual BF16 operations on every visible CUDA device before torchrun."""
import sys
import torch

expected = int(sys.argv[1])
if torch.cuda.device_count() != expected:
    raise SystemExit(f'Expected {expected} visible GPUs, found {torch.cuda.device_count()}. Check the allocation.')
if expected > 1 and not torch.distributed.is_nccl_available():
    raise SystemExit('This Torch build lacks NCCL')
for index in range(expected):
    with torch.cuda.device(index):
        if not torch.cuda.is_bf16_supported():
            raise SystemExit(f'BF16 unavailable on device {index}')
        x = torch.ones(128, 128, device=f'cuda:{index}', dtype=torch.bfloat16)
        if (x@x)[0, 0].item() != 128:
            raise RuntimeError('Matrix multiplication failed')
        props = torch.cuda.get_device_properties(index)
        print(index, props.name, f'{props.total_memory/2**30:.1f} GiB', torch.cuda.get_device_capability(index))
