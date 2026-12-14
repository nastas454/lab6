
import argparse

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

import common as cm
import common_dist as dd


def run_timed(mode, train, rank, world, log):
    loss_fn = nn.CrossEntropyLoss()
    model = cm.build_model()
    ddp = DDP(model)
    opt = cm.make_optimizer(ddp, cm.LR0)
    loader, sampler = dd.make_loader(train, rank, world, cm.B // world)

    if mode == "sync":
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
    res = dd.summarize_times(times, cm.B)
    log(f"  t_step (медіана) = {res['t_step_ms']:.2f} мс")
    log(f"  t (50 кроків)    = {res['t_50_steps_s']:.3f} с")
    log(f"  X = {res['X']:.1f} прикл./с")
    return res


def run_train(train, test, rank, world, log, lr=cm.LR0):
    loss_fn = nn.CrossEntropyLoss()
    model = cm.build_model()
    ddp = DDP(model)
    opt = cm.make_optimizer(ddp, lr)
    loader, sampler = dd.make_loader(train, rank, world, cm.B // world)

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
        log(f"  епоха {epoch + 1}/{cm.N_EP}: кроків {len(ep_losses)}, "
            f"середня втрата {sum(ep_losses) / len(ep_losses):.4f}, найбільша {max(ep_losses):.4f}")
    train_time = cm.now() - t0

    acc = auc = None
    if rank == 0:
        acc, auc = cm.evaluate(model, test)
        log(f"  ACC = {acc:.4f}, AUC = {auc:.4f}, час навчання = {train_time:.1f} с")
    dist.barrier()
    return {"lr": lr, "steps_total": len(step_losses), "step_losses": step_losses,
            "max_loss_last_epoch": max(step_losses[-len(ep_losses):]),
            "acc": acc, "auc": auc, "train_time_s": train_time}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sync", "nosync", "train"], required=True)
    args = ap.parse_args()

    rank, world, log = dd.setup(f"step2_ddp_{args.mode}")
    try:
        assert world == cm.P_MAX, f"Очікується {cm.P_MAX} процесів, отримано {world}"
        log(f"== DDP, режим {args.mode}: P = {world}, b = {cm.B // world}, "
            f"n_th = {torch.get_num_threads()}, eta = {cm.LR0} ==")
        path = cm.DATA_DIR / f"{cm.DATASET}.npz"
        train = cm.load_split(path, "train", n=cm.N_TRAIN)

        if args.mode == "train":
            test = cm.load_split(path, "test")
            res = run_train(train, test, rank, world, log)
        else:
            res = run_timed(args.mode, train, rank, world, log)

        if rank == 0:
            out = {"mode": args.mode, "P": world, "b": cm.B // world, "B": cm.B,
                   "n_th": torch.get_num_threads(), **res}
            path_out = cm.save_json(f"step2_ddp_{args.mode}", out)
            log(f"\nРезультати записано: {path_out}")
    finally:
        log.close()
        dd.shutdown()


if __name__ == "__main__":
    main()