import statistics

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import common as cm


class NullLog:

    def __call__(self, msg=""):
        pass

    def close(self):
        pass


def setup(name):
    torch.set_num_threads(cm.get_n_th())
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()
    log = cm.RunLog(name) if rank == 0 else NullLog()
    return rank, world, log


def shutdown():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def broadcast_weights(model):
    for p in model.parameters():
        dist.broadcast(p.data, src=0)


def make_loader(train, rank, world, b):
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(train, batch_size=b, sampler=sampler, drop_last=True)
    return loader, sampler


def timed_steps(step_fn, loader, sampler):
    sampler.set_epoch(0)
    it = iter(loader)
    times, extras = [], []
    for i in range(cm.WARMUP_STEPS + cm.MEASURE_STEPS):
        x, y = next(it)
        t0 = cm.now()
        extra = step_fn(x, y)
        dt = cm.now() - t0
        if i >= cm.WARMUP_STEPS:
            times.append(dt)
            extras.append(extra)
    return times, extras


def summarize_times(times, B_global):
    t_total = sum(times)
    return {
        "t_step_ms": statistics.median(times) * 1000,
        "t_50_steps_s": t_total,
        "X": cm.MEASURE_STEPS * B_global / t_total,
        "step_times_ms": [t * 1000 for t in times],
    }