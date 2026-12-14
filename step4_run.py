
import argparse
import json
import os
import statistics
import subprocess
import sys

import common as cm

RUN_TIMEOUT_S = 300
CONSOLE_DIR = cm.RESULTS_DIR / "console"
LR_P = cm.LR0 * cm.P_MAX


def run_torchrun(P, script, script_args, name, log):
    CONSOLE_DIR.mkdir(exist_ok=True)
    console = CONSOLE_DIR / f"{name}.txt"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc_per_node={P}", script, *script_args]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    with open(console, "wb") as f:
        try:
            code = subprocess.run(cmd, cwd=cm.ROOT, stdout=f, stderr=subprocess.STDOUT,
                                  env=env, timeout=RUN_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    path = cm.RESULTS_DIR / f"{name}.json"
    if code != 0 or not path.exists():
        log(f"ПОМИЛКА: {name}, код {code}. Вивід: {console}")
        log(console.read_text(encoding="utf-8", errors="replace")[-3000:])
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def launch_all(repeats, force):
    log = cm.RunLog("step4_run")
    try:
        for i in range(1, repeats + 1):
            for P in range(1, cm.P_MAX):
                name = f"scaling_weak_P{P}_sync_r{i}"
                if (cm.RESULTS_DIR / f"{name}.json").exists() and not force:
                    log(f"  пропуск (вже є): {name}")
                    continue
                r = run_torchrun(P, "scaling_run.py",
                                 ["--scheme", "weak", "--mode", "sync", "--tag", f"r{i}"], name, log)
                log(f"  weak P={P} r{i}: B_P = {r['B_P']}, t_step = {r['t_step_ms']:.2f} мс, X = {r['X']:.1f}")

        for P, lr in ((1, cm.LR0), (cm.P_MAX, LR_P)):
            name = f"step4_train_P{P}_lr{lr:g}"
            if (cm.RESULTS_DIR / f"{name}.json").exists() and not force:
                log(f"  пропуск (вже є): {name}")
                continue
            r = run_torchrun(P, "step4_train.py", ["--lr", str(lr)], name, log)
            log(f"  навчання P={P}, eta={lr:g}: кроків {r['steps_total']}, "
                f"ACC = {r['acc']}, AUC = {r['auc']}, розійшлося = {r['diverged']}")
    finally:
        log.close()


def load(name):
    with open(cm.RESULTS_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def analyze():
    log = cm.RunLog("step4_summary")
    try:
        rows = []
        for P in range(1, cm.P_MAX):
            runs = [json.load(open(p, encoding="utf-8"))
                    for p in sorted(cm.RESULTS_DIR.glob(f"scaling_weak_P{P}_sync_r*.json"))]
            if not runs:
                log(f"P={P}: немає результатів weak scaling")
                continue
            rows.append({"P": P, "B_P": runs[0]["B_P"],
                         "t_step_ms": statistics.median(r["t_step_ms"] for r in runs),
                         "X": statistics.median(r["X"] for r in runs),
                         "X_runs": [r["X"] for r in runs], "source": f"weak, {len(runs)} повтори"})
        s3 = load("step3_summary")
        p4 = next(r for r in s3["rows"] if r["P"] == cm.P_MAX)
        rows.append({"P": cm.P_MAX, "B_P": cm.B, "t_step_ms": p4["t_step_ms"], "X": p4["X"],
                     "X_runs": p4["X_runs"], "source": "таблиця 3"})
        X1 = rows[0]["X"]
        for r in rows:
            r["S_w"] = r["X"] / X1
            r["E_w"] = r["S_w"] / r["P"]

        log(f"Таблиця 4. Weak scaling, b = {cm.B_LOCAL}")
        log(f"{'P':>2s} {'B_P':>4s} {'t_step,мс':>10s} {'X':>9s} {'S_w':>6s} {'E_w':>6s}  джерело")
        for r in rows:
            log(f"{r['P']:2d} {r['B_P']:4d} {r['t_step_ms']:10.2f} {r['X']:9.1f} "
                f"{r['S_w']:6.3f} {r['E_w']:6.3f}  {r['source']}")
        log("\nРозкид X за повторами:")
        for r in rows:
            log(f"  P={r['P']}: " + ", ".join(f"{x:.0f}" for x in r["X_runs"]))

        t1 = load(f"step4_train_P1_lr{cm.LR0:g}")
        t2 = load("step2_ddp_train")
        t3 = load(f"step4_train_P{cm.P_MAX}_lr{LR_P:g}")
        t5 = [
            {"mode": "P = 1", "B_P": t1["B_P"], "lr": t1["lr"], "steps": t1["steps_total"],
             "acc": t1["acc"], "auc": t1["auc"], "max_loss_last": t1["max_loss_last_epoch"],
             "diverged": t1["diverged"]},
            {"mode": f"P = {cm.P_MAX}, з кроку 2", "B_P": t2["B"], "lr": t2["lr"],
             "steps": t2["steps_total"], "acc": t2["acc"], "auc": t2["auc"],
             "max_loss_last": t2["max_loss_last_epoch"], "diverged": False},
            {"mode": f"P = {cm.P_MAX}", "B_P": t3["B_P"], "lr": t3["lr"], "steps": t3["steps_total"],
             "acc": t3["acc"], "auc": t3["auc"], "max_loss_last": t3["max_loss_last_epoch"],
             "diverged": t3["diverged"]},
        ]
        log("\nТаблиця 5. Якість за різних глобальних батчів")
        log(f"{'Режим':18s} {'B_P':>4s} {'eta':>6s} {'кроків':>7s} {'ACC':>7s} {'AUC':>7s} "
            f"{'макс.втрата':>12s}")
        for r in t5:
            log(f"{r['mode']:18s} {r['B_P']:4d} {r['lr']:6g} {r['steps']:7d} "
                f"{fmt(r['acc'], '.4f'):>7s} {fmt(r['auc'], '.4f'):>7s} {r['max_loss_last']:12.4f}"
                + ("  (розійшлося)" if r["diverged"] else ""))

        cm.save_json("step4_summary", {"table4": rows, "table5": t5})
        log(f"\nПідсумок записано: {cm.RESULTS_DIR / 'step4_summary.json'}")
    finally:
        log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if not args.analyze_only:
        launch_all(args.repeats, args.force)
    analyze()


if __name__ == "__main__":
    main()