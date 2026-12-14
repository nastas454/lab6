
import argparse
import math
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

import common as cm
import common_dist as dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, required=True)
    args = ap.parse_args()

    P = int(os.environ["WORLD_SIZE"])
    b = cm.B_LOCAL
    name = f"step4_train_P{P}_lr{args.lr:g}"
    rank, world, log = dd.setup(name)
    try:
        log(f"== DDP, навчання: P = {world}, b = {b}, B_P = {world * b}, eta = {args.lr}, "
            f"n_th = {torch.get_num_threads()} ==")
        path = cm.DATA_DIR / f"{cm.DATASET}.npz"
        train = cm.load_split(path, "train", n=cm.N_TRAIN)
        test = cm.load_split(path, "test")

        loss_fn = nn.CrossEntropyLoss()
        model = cm.build_model()
        ddp = DDP(model)
        opt = cm.make_optimizer(ddp, args.lr)
        loader, sampler = dd.make_loader(train, rank, world, b)
        log(f"кроків за епоху = {len(loader)}, за {cm.N_EP} епох = {len(loader) * cm.N_EP}")

        step_losses = []
        t0 = cm.now()
        for epoch in range(cm.N_EP):
            sampler.set_epoch(epoch)
            ep_losses = []
            for x, y in loader:
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(ddp(x), y)
                loss.backward()
                opt.step()
                l = loss.detach().clone()
                dist.all_reduce(l, op=dist.ReduceOp.SUM)
                ep_losses.append(float(l) / world)
            step_losses.extend(ep_losses)
            finite = [v for v in ep_losses if math.isfinite(v)]
            mean = sum(finite) / len(finite) if finite else float("nan")
            mx = max(ep_losses) if len(finite) == len(ep_losses) else float("nan")
            log(f"  епоха {epoch + 1}/{cm.N_EP}: кроків {len(ep_losses)}, "
                f"середня втрата {mean:.4f}, найбільша {mx:.4f}")
        train_time = cm.now() - t0

        diverged = not all(math.isfinite(v) for v in step_losses)
        max_last = (max(ep_losses) if all(math.isfinite(v) for v in ep_losses) else float("nan"))

        acc = auc = None
        if rank == 0:
            try:
                acc, auc = cm.evaluate(model, test)
                log(f"  ACC = {acc:.4f}, AUC = {auc:.4f}, час навчання = {train_time:.1f} с")
            except ValueError as e:
                log(f"  Оцінка неможлива (значення NaN у виході моделі): {e}")
            if diverged:
                log("  Навчання розійшлося: втрата стала нескінченною або NaN")
        dist.barrier()

        if rank == 0:
            out = {"P": world, "b": b, "B_P": world * b, "lr": args.lr,
                   "steps_per_epoch": len(loader), "steps_total": len(step_losses),
                   "step_losses": step_losses, "max_loss_last_epoch": max_last,
                   "diverged": diverged, "acc": acc, "auc": auc, "train_time_s": train_time}
            path_out = cm.save_json(name, out)
            log(f"Результати записано: {path_out}")
    finally:
        log.close()
        dd.shutdown()


if __name__ == "__main__":
    main()