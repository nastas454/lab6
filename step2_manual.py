
import statistics

import torch
import torch.distributed as dist
from torch import nn

import common as cm
import common_dist as dd


def manual_sync(model, world):
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world


def check_equivalence(train, rank, world, log):
    loss_fn = nn.CrossEntropyLoss()
    model = cm.build_model()
    dd.broadcast_weights(model)
    x, y = train.tensors[0][:cm.B], train.tensors[1][:cm.B]

    model.zero_grad(set_to_none=True)
    loss_fn(model(x), y).backward()
    g = [p.grad.detach().clone() for p in model.parameters()]

    model.zero_grad(set_to_none=True)
    xr, yr = x[rank::world], y[rank::world]
    loss_fn(model(xr), yr).backward()
    manual_sync(model, world)
    gbar = [p.grad.detach().clone() for p in model.parameters()]

    names = [n for n, _ in model.named_parameters()]
    per_tensor = {}
    for n, a, b in zip(names, g, gbar):
        per_tensor[n] = float((a - b).abs().max() / a.abs().max().clamp_min(1e-30))
    max_ratio = max(per_tensor.values())
    global_ratio = (max(float((a - b).abs().max()) for a, b in zip(g, gbar))
                    / max(float(a.abs().max()) for a in g))
    log(f"  локальний розмір частини батча: {len(yr)}")
    for n, r in per_tensor.items():
        log(f"  {n:20s} max|g-ḡ|/max|g| = {r:.3e}")
    log(f"  найбільше за тензорами: {max_ratio:.3e}")
    log(f"  (за глобальним max|g| усіх тензорів: {global_ratio:.3e})")
    return {"per_tensor": per_tensor, "max_ratio": max_ratio, "global_ratio": global_ratio}


def check_weights(train, rank, world, log, n_steps=50):
    loss_fn = nn.CrossEntropyLoss()
    model = cm.build_model()
    dd.broadcast_weights(model)
    opt = cm.make_optimizer(model, cm.LR0)
    loader, sampler = dd.make_loader(train, rank, world, cm.B // world)
    sampler.set_epoch(0)
    for i, (x, y) in enumerate(loader):
        if i == n_steps:
            break
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        manual_sync(model, world)
        opt.step()
    s = torch.stack([p.data.double().sum() for p in model.parameters()]).sum().reshape(1)
    gathered = [torch.zeros(1, dtype=torch.float64) for _ in range(world)]
    dist.all_gather(gathered, s)
    sums = [float(t) for t in gathered]
    diff = max(sums) - min(sums)
    for r, v in enumerate(sums):
        log(f"  rank {r}: сума ваг = {v:.15f}")
    log(f"  різниця найбільшої і найменшої суми = {diff:.3e}")
    return {"weight_sums": sums, "weight_sum_diff": diff}


def measure(train, rank, world, log):
    loss_fn = nn.CrossEntropyLoss()
    model = cm.build_model()
    dd.broadcast_weights(model)
    opt = cm.make_optimizer(model, cm.LR0)
    loader, sampler = dd.make_loader(train, rank, world, cm.B // world)

    def step_fn(x, y):
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        t_a = cm.now()
        manual_sync(model, world)
        t_sync = cm.now() - t_a
        opt.step()
        return t_sync

    times, syncs = dd.timed_steps(step_fn, loader, sampler)
    res = dd.summarize_times(times, cm.B)
    res["t_sync_ms"] = statistics.median(syncs) * 1000
    res["sync_fraction"] = res["t_sync_ms"] / res["t_step_ms"]
    res["t_sync_ms_list"] = [s * 1000 for s in syncs]
    log(f"  t_step (медіана) = {res['t_step_ms']:.2f} мс")
    log(f"  t_sync (медіана) = {res['t_sync_ms']:.2f} мс")
    log(f"  частка обміну    = {res['sync_fraction']:.3f}")
    log(f"  X = {res['X']:.1f} прикл./с")
    return res


def main():
    rank, world, log = dd.setup("step2_manual")
    try:
        assert world == cm.P_MAX, f"Очікується {cm.P_MAX} процесів, отримано {world}"
        log(f"== Ручна синхронізація: P = {world}, b = {cm.B // world}, n_th = {torch.get_num_threads()} ==")
        path = cm.DATA_DIR / f"{cm.DATASET}.npz"
        train = cm.load_split(path, "train", n=cm.N_TRAIN)

        log("\n-- Еквівалентність градієнтів на першому батчі --")
        eq = check_equivalence(train, rank, world, log)
        log("\n-- Збіг ваг після 50 кроків --")
        wt = check_weights(train, rank, world, log)
        log("\n-- Вимір швидкості (10 прогріву + 50 вимірюваних) --")
        sp = measure(train, rank, world, log)

        if rank == 0:
            out = {"P": world, "b": cm.B // world, "B": cm.B, "n_th": torch.get_num_threads(),
                   **eq, **wt, **sp}
            path_out = cm.save_json("step2_manual", out)
            log(f"\nРезультати записано: {path_out}")
    finally:
        log.close()
        dd.shutdown()


if __name__ == "__main__":
    main()