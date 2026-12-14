
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

DATASET, K, C = "pathmnist", 9, 3
C1, C2, H = 16, 32, 128
B = 96
P_MAX = 4
K_C = 20
S_F = 50
N_TRAIN = 7000
N_EP = 3
LR = 0.02
MOMENTUM = 0.9
C_PHYS = 8
N_TH = C_PHYS // P_MAX

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", f"{DATASET}.npz")
RES = os.path.join(HERE, "results")
MODE = os.environ.get("STEP5_MODE", "fail")
CKPT = os.path.join(RES, f"step5_{MODE}_ckpt.pt")
MARKER = os.path.join(RES, "step5_fail_marker.json")
LOSSLOG = os.path.join(RES, f"step5_{MODE}_losses.jsonl")
EVENTS = os.path.join(RES, f"step5_{MODE}_events.json")


def load_split(split, n=None):
    d = np.load(DATA)
    x = d[f"{split}_images"][:n]
    y = d[f"{split}_labels"][:n].reshape(-1)
    if x.ndim == 3:
        x = x[:, None, :, :]
    else:
        x = x.transpose(0, 3, 1, 2)
    x = torch.from_numpy(np.ascontiguousarray(x)).float()
    x = (x / 255 - 0.5) / 0.5
    return TensorDataset(x, torch.from_numpy(y.astype(np.int64)))


class Net(nn.Module):
    def __init__(self, C, c1, c2, h, K):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(C, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(7 * 7 * c2, h), nn.ReLU(), nn.Linear(h, K),
        )

    def forward(self, x):
        return self.head(self.features(x))


def evaluate(model, test):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for i in range(0, len(test), 512):
            x, y = test[i:i + 512]
            probs.append(torch.softmax(model(x), dim=1))
            ys.append(y)
    prob = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()
    acc = float((prob.argmax(1) == y).mean())
    auc = float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    return acc, auc


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    torch.set_num_threads(N_TH)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == P_MAX, f"очікується {P_MAX} процесів, а не {world}"
    os.makedirs(RES, exist_ok=True)

    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=120))

    train = load_split("train", N_TRAIN)
    test = load_split("test")
    b = B // world

    torch.manual_seed(0)
    model = DDP(Net(C, C1, C2, H, K))
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    loss_fn = nn.CrossEntropyLoss()
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(train, batch_size=b, sampler=sampler, drop_last=True)
    n_e = len(loader)

    step, start_epoch, skip, restored, t_c = 0, 0, 0, False, None
    if os.path.exists(CKPT):
        st = torch.load(CKPT, map_location="cpu")
        model.module.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, start_epoch, skip = st["step"], st["epoch"], st["step_in_epoch"]
        t_c = st["t_c"]
        restored = True
        if skip >= n_e:
            start_epoch, skip = start_epoch + 1, 0
    if rank == 0:
        print(f"[rank 0] режим={MODE} кроків за епоху={n_e} "
              f"{'відновлено з кроку ' + str(step) if restored else 'старт з нуля'}", flush=True)
    dist.barrier()

    log = open(LOSSLOG, "a", encoding="utf8") if rank == 0 else None
    first_after_restore_done = False
    t_start = time.time()

    for epoch in range(start_epoch, N_EP):
        sampler.set_epoch(epoch)
        model.train()
        for i, (x, y) in enumerate(loader):
            if epoch == start_epoch and i < skip:
                continue

            if (MODE == "fail" and step + 1 == S_F and rank == world - 1
                    and not os.path.exists(MARKER)):
                with open(MARKER, "w", encoding="utf8") as f:
                    json.dump({"t_f": time.time(), "steps_done": step, "rank": rank}, f)
                    f.flush()
                    os.fsync(f.fileno())
                os._exit(1)

            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            step += 1

            lv = loss.detach().clone()
            dist.all_reduce(lv, op=dist.ReduceOp.SUM)
            lv = lv.item() / world

            if rank == 0:
                log.write(json.dumps({"step": step, "loss": lv, "restored": restored,
                                      "t": time.time()}) + "\n")
                log.flush()
                if restored and not first_after_restore_done:
                    first_after_restore_done = True
                    with open(EVENTS, "w", encoding="utf8") as f:
                        json.dump({"t_first_step_after_restore": time.time(),
                                   "first_step_after_restore": step,
                                   "t_c": t_c, "restored_from_step": skip_step(step, restored)}, f)

            if MODE == "fail" and step % K_C == 0:
                if rank == 0:
                    state = {"model": model.module.state_dict(), "opt": opt.state_dict(),
                             "epoch": epoch, "step_in_epoch": i + 1, "step": step,
                             "t_c": time.time()}
                    torch.save(state, CKPT + ".tmp")
                    os.replace(CKPT + ".tmp", CKPT)
                dist.barrier()

    dist.barrier()
    if rank == 0:
        acc, auc = evaluate(model.module, test)
        out = {"mode": MODE, "total_steps": step, "acc": acc, "auc": auc,
               "restored": restored, "run_seconds": time.time() - t_start}
        with open(os.path.join(RES, f"step5_{MODE}_final.json"), "w", encoding="utf8") as f:
            json.dump(out, f)
        print(f"[rank 0] готово: кроків={step} ACC={acc:.4f} AUC={auc:.4f}", flush=True)
        log.close()
    dist.destroy_process_group()


def skip_step(step, restored):
    return step - 1 if restored else None


if __name__ == "__main__":
    sys.exit(main())