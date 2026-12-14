
import argparse
import os

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

import common as cm
import common_dist as dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["strong", "weak"], required=True)
    ap.add_argument("--mode", choices=["sync", "nosync"], required=True)
    ap.add_argument("--tag", default="r1")
    args = ap.parse_args()

    P = int(os.environ["WORLD_SIZE"])
    b = cm.B // P if args.scheme == "strong" else cm.B_LOCAL
    name = f"scaling_{args.scheme}_P{P}_{args.mode}_{args.tag}"

    rank, world, log = dd.setup(name)
    try:
        B_P = world * b
        log(f"== {args.scheme}, режим {args.mode}: P = {world}, b = {b}, B_P = {B_P}, "
            f"n_th = {torch.get_num_threads()}, eta = {cm.LR0} ==")
        train = cm.load_split(cm.DATA_DIR / f"{cm.DATASET}.npz", "train", n=cm.N_TRAIN)

        loss_fn = nn.CrossEntropyLoss()
        model = cm.build_model()
        ddp = DDP(model)
        opt = cm.make_optimizer(ddp, cm.LR0)
        loader, sampler = dd.make_loader(train, rank, world, b)

        if args.mode == "sync":
            def step_fn(x, y):
                opt.zero_grad(set_to_none=True)
                loss_fn(ddp(x), y).backward()
                opt.step()
        else:
            def step_fn(x, y):
                opt.zero_grad(set_to_none=True)
                with ddp.no_sync():
                    loss_fn(ddp(x), y).backward()
                opt.step()

        times, _ = dd.timed_steps(step_fn, loader, sampler)
        res = dd.summarize_times(times, B_P)
        log(f"  t_step (медіана) = {res['t_step_ms']:.2f} мс")
        log(f"  t (50 кроків)    = {res['t_50_steps_s']:.3f} с")
        log(f"  X = {res['X']:.1f} прикл./с")

        if rank == 0:
            out = {"scheme": args.scheme, "mode": args.mode, "tag": args.tag,
                   "P": world, "b": b, "B_P": B_P, "n_th": torch.get_num_threads(), **res}
            path_out = cm.save_json(name, out)
            log(f"Результати записано: {path_out}")
    finally:
        log.close()
        dd.shutdown()


if __name__ == "__main__":
    main()