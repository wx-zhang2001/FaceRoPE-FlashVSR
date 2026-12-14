"""Index-only coordination for single-node extraction and training."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
import tempfile


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf8', delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


@contextmanager
def exclusive(path):
    with Path(path).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def selection(total, offset, limit, rank, world):
    if min(offset, limit, total) < 0 or not 0 <= rank < world:
        raise ValueError('Invalid shard')
    stop = min(total, offset+limit) if limit else total
    if stop <= offset:
        raise ValueError('No candidates in the requested range')
    return range(offset+rank, stop, world)


class Schedule:
    """Shuffle all samples once per epoch, then assign distinct positions to ranks."""
    def __init__(self, size, seed, world, rank):
        if not 0 <= rank < world or size < 1:
            raise ValueError('Invalid distributed sample schedule')
        self.size, self.seed, self.world, self.rank = size, seed, world, rank
        self.rounds = max(1, size//world)
        self.epoch = None

    def at(self, micro_step):
        epoch, batch = divmod(micro_step, self.rounds)
        if epoch != self.epoch:
            self.order = list(range(self.size))
            random.Random(self.seed+epoch).shuffle(self.order)
            self.epoch = epoch
        return self.order[(batch*self.world+self.rank) % self.size]


def validate_outputs(root, settings):
    path = root/'cache.json'
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("Different cache settings, assets or CSV. Use a new --cache directory.")
