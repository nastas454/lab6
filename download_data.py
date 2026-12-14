
import sys
import urllib.request

import numpy as np

from common import DATA_DIR, DATASET

URL = f"https://zenodo.org/records/10519652/files/{DATASET}.npz?download=1"
TARGET = DATA_DIR / f"{DATASET}.npz"


def progress(blocks, block_size, total):
    if total > 0:
        done = min(blocks * block_size, total)
        sys.stdout.write(f"\r{done / 2**20:7.1f} / {total / 2**20:.1f} МіБ")
        sys.stdout.flush()


def main():
    if not TARGET.exists():
        print(f"Завантаження {URL}")
        urllib.request.urlretrieve(URL, TARGET, progress)
        print()
    d = np.load(TARGET)
    print("Файл:", TARGET)
    for k in ["train_images", "train_labels", "test_images", "test_labels"]:
        print(f"  {k}: {d[k].shape}, {d[k].dtype}")
    assert d["train_images"].shape == (89996, 28, 28, 3), "Неочікуваний розмір train"
    assert d["test_images"].shape == (7180, 28, 28, 3), "Неочікуваний розмір test"
    print("OK: датасет PathMNIST завантажено й перевірено")


if __name__ == "__main__":
    main()