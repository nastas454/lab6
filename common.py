
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

VARIANT = 17
DATASET = "pathmnist"
K = 9
C = 3
C1, C2, H = 16, 32, 128
P_MAX = 4
B = 96
B_LOCAL = B // P_MAX
K_C = 20
S_F = 50
N_TRAIN = 7000
N_EP = 3
LR0 = 0.02
MOMENTUM = 0.9
WARMUP_STEPS = 10
MEASURE_STEPS = 50


C_PHYS_OVERRIDE = None


def get_c_phys():
    if C_PHYS_OVERRIDE is not None:
        return int(C_PHYS_OVERRIDE)
    import psutil
    n = psutil.cpu_count(logical=False)
    if n is None:
        raise RuntimeError("Не вдалося визначити фізичні ядра: задайте C_PHYS_OVERRIDE у common.py")
    return n


def get_n_th():
    return max(1, get_c_phys() // P_MAX)


def cpu_name():
    try:
        system = platform.system()
        if system == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                capture_output=True, text=True, timeout=20)
            name = out.stdout.strip()
            if name:
                return name
        elif system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=20)
            if out.stdout.strip():
                return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or "невідомо"


def stand_info():
    import psutil
    return {
        "cpu": cpu_name(),
        "c_phys": get_c_phys(),
        "c_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "n_th": get_n_th(),
    }


class RunLog:

    def __init__(self, name):
        self.path = RESULTS_DIR / f"{name}.log"
        self.f = open(self.path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def save_json(name, obj):
    path = RESULTS_DIR / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def load_split(path, split, n=None):
    d = np.load(path)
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
            nn.Flatten(), nn.Linear(7 * 7 * c2, h), nn.ReLU(),
            nn.Linear(h, K),
        )

    def forward(self, x):
        return self.head(self.features(x))


def n_params_formula(C, c1, c2, h, K):
    return 9 * C * c1 + c1 + 9 * c1 * c2 + c2 + 49 * c2 * h + h + h * K + K


def build_model():
    torch.manual_seed(0)
    return Net(C, C1, C2, H, K)


def make_optimizer(model, lr=LR0):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)


def evaluate(model, test_ds):
    from sklearn.metrics import roc_auc_score
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for i in range(0, len(test_ds), 1000):
            x, y = test_ds[i:i + 1000]
            logits = model(x)
            probs.append(torch.softmax(logits.double(), dim=1).numpy())
            labels.append(y.numpy())
    prob = np.concatenate(probs)
    y = np.concatenate(labels)
    acc = float((prob.argmax(axis=1) == y).mean())
    auc = float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    model.train()
    return acc, auc


def now():
    return time.perf_counter()