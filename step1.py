
import statistics

import torch
from torch import nn
from torch.utils.data import DataLoader

import common as cm


def make_loader(train):
    g = torch.Generator()
    g.manual_seed(0)
    return DataLoader(train, batch_size=cm.B, shuffle=True, drop_last=True, generator=g), g


def train_epochs(train, test, log):
    model = cm.build_model()
    opt = cm.make_optimizer(model, cm.LR0)
    loss_fn = nn.CrossEntropyLoss()
    loader, g = make_loader(train)

    step_losses = []
    t0 = cm.now()
    for epoch in range(cm.N_EP):
        g.manual_seed(epoch)
        epoch_losses = []
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            epoch_losses.append(loss.item())
        step_losses.extend(epoch_losses)
        log(f"  епоха {epoch + 1}/{cm.N_EP}: кроків {len(epoch_losses)}, "
            f"середня втрата {sum(epoch_losses) / len(epoch_losses):.4f}, "
            f"найбільша {max(epoch_losses):.4f}")
    train_time = cm.now() - t0
    acc, auc = cm.evaluate(model, test)
    return acc, auc, step_losses, train_time


def measure_speed(train):

    model = cm.build_model()
    opt = cm.make_optimizer(model, cm.LR0)
    loss_fn = nn.CrossEntropyLoss()
    loader, g = make_loader(train)
    g.manual_seed(0)
    it = iter(loader)

    times = []
    for i in range(cm.WARMUP_STEPS + cm.MEASURE_STEPS):
        x, y = next(it)
        t0 = cm.now()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        dt = cm.now() - t0
        if i >= cm.WARMUP_STEPS:
            times.append(dt)
    t_total = sum(times)
    t_step = statistics.median(times)
    X = cm.MEASURE_STEPS * cm.B / t_total
    return t_step, t_total, X, times


def main():
    log = cm.RunLog("step1")
    try:
        stand = cm.stand_info()
        torch.set_num_threads(stand["n_th"])
        log("== Стенд ==")
        for k, v in stand.items():
            log(f"  {k}: {v}")
        cm.save_json("step1_stand", stand)

        path = cm.DATA_DIR / f"{cm.DATASET}.npz"
        train = cm.load_split(path, "train", n=cm.N_TRAIN)
        test = cm.load_split(path, "test")
        log(f"\n== Дані == train {len(train)}, test {len(test)}")

        model = cm.build_model()
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params == cm.n_params_formula(cm.C, cm.C1, cm.C2, cm.H, cm.K)
        n_tensors = len(list(model.parameters()))
        M_bytes = 4 * n_params
        log(f"n_params = {n_params}, тензорів параметрів = {n_tensors}, "
            f"M = {M_bytes} байт = {M_bytes / 2**20:.3f} МіБ")
        steps_per_epoch = len(train) // cm.B
        log(f"B = {cm.B}, кроків за епоху = {steps_per_epoch}, "
            f"за {cm.N_EP} епох = {steps_per_epoch * cm.N_EP}")

        log(f"\n== Навчання, 1 процес, B={cm.B}, eta={cm.LR0}, n_th={stand['n_th']} ==")
        acc, auc, step_losses, train_time = train_epochs(train, test, log)
        log(f"ACC = {acc:.4f}, AUC = {auc:.4f}, час навчання = {train_time:.1f} с")

        log(f"\n== Вимір швидкості: {cm.WARMUP_STEPS} кроків прогріву + {cm.MEASURE_STEPS} вимірюваних ==")
        t_step, t_total, X, times = measure_speed(train)
        log(f"t_step (медіана) = {t_step * 1000:.2f} мс")
        log(f"t (50 кроків) = {t_total:.3f} с")
        log(f"X(1) = {X:.1f} прикл./с")

        result = {
            "variant": cm.VARIANT,
            "dataset": cm.DATASET, "K": cm.K, "C": cm.C,
            "c1_c2_h": [cm.C1, cm.C2, cm.H],
            "n_params": n_params, "n_tensors": n_tensors,
            "M_bytes": M_bytes, "M_mib": M_bytes / 2**20,
            "N": len(train), "B": cm.B, "P_max": cm.P_MAX, "b": cm.B_LOCAL,
            "n_th": stand["n_th"], "eta0": cm.LR0, "n_ep": cm.N_EP,
            "steps_per_epoch": steps_per_epoch,
            "steps_total": len(step_losses),
            "acc_1proc": acc, "auc_1proc": auc,
            "train_time_s": train_time,
            "step_losses": step_losses,
            "t_step_ms": t_step * 1000, "t_50_steps_s": t_total, "X1": X,
            "step_times_ms": [t * 1000 for t in times],
        }
        path_out = cm.save_json("step1_result", result)
        log(f"\nРезультати записано: {path_out}")
    finally:
        log.close()


if __name__ == "__main__":
    main()