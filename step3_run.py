
import argparse
import json
import os
import statistics
import subprocess
import sys

import common as cm

SCHEME = "strong"


RUN_TIMEOUT_S = 300
CONSOLE_DIR = cm.RESULTS_DIR / "console"


def run_one(P, mode, tag, log):
    CONSOLE_DIR.mkdir(exist_ok=True)
    name = f"scaling_{SCHEME}_P{P}_{mode}_{tag}"
    console = CONSOLE_DIR / f"{name}.txt"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc_per_node={P}", "scaling_run.py",
           "--scheme", SCHEME, "--mode", mode, "--tag", tag]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    with open(console, "wb") as f:
        try:
            proc = subprocess.run(cmd, cwd=cm.ROOT, stdout=f, stderr=subprocess.STDOUT,
                                  env=env, timeout=RUN_TIMEOUT_S)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    path = cm.RESULTS_DIR / f"{name}.json"
    if code != 0 or not path.exists():
        log(f"ПОМИЛКА: P={P}, {mode}, {tag}, код {code}. Вивід: {console}")
        tail = console.read_text(encoding="utf-8", errors="replace")[-3000:]
        log(tail)
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    log(f"  P={P} {mode:6s} {tag}: t_step = {r['t_step_ms']:.2f} мс, X = {r['X']:.1f}")


def launch_all(repeats, force):
    log = cm.RunLog("step3_run")
    try:
        for i in range(1, repeats + 1):
            tag = f"r{i}"
            for P in range(1, cm.P_MAX + 1):
                for mode in ("sync", "nosync"):
                    out = cm.RESULTS_DIR / f"scaling_{SCHEME}_P{P}_{mode}_{tag}.json"
                    if out.exists() and not force:
                        log(f"  пропуск (вже є): {out.name}")
                        continue
                    run_one(P, mode, tag, log)
    finally:
        log.close()


def load_runs(P, mode):
    runs = []
    for path in sorted(cm.RESULTS_DIR.glob(f"scaling_{SCHEME}_P{P}_{mode}_r*.json")):
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def analyze():
    log = cm.RunLog("step3_summary")
    try:
        rows = []
        for P in range(1, cm.P_MAX + 1):
            sync, ns = load_runs(P, "sync"), load_runs(P, "nosync")
            if not sync or not ns:
                log(f"P={P}: немає результатів, пропуск")
                continue
            t = statistics.median(r["t_step_ms"] for r in sync)
            t_ns = statistics.median(r["t_step_ms"] for r in ns)
            X = statistics.median(r["X"] for r in sync)
            rows.append({"P": P, "b": sync[0]["b"], "t_step_ms": t, "t_step_ns_ms": t_ns,
                         "X": X, "n_repeats": len(sync),
                         "X_runs": [r["X"] for r in sync],
                         "t_step_runs_ms": [r["t_step_ms"] for r in sync]})
        if not rows:
            log("Немає даних для аналізу")
            return
        X1 = rows[0]["X"]
        for r in rows:
            P = r["P"]
            r["S"] = r["X"] / X1
            r["E"] = r["S"] / P
            r["e"] = None if P == 1 else (1 / r["S"] - 1 / P) / (1 - 1 / P)
            r["t_comm_exp_ms"] = r["t_step_ms"] - r["t_step_ns_ms"]
            r["c"] = r["t_comm_exp_ms"] / r["t_step_ms"]

        log(f"Таблиця 3. Strong scaling, B = {cm.B} (медіана за повторами: {rows[0]['n_repeats']})")
        log(f"{'P':>2s} {'b':>3s} {'t_step':>8s} {'t_step,ns':>9s} {'X':>9s} "
            f"{'S':>6s} {'E':>6s} {'e':>7s} {'c':>7s}")
        for r in rows:
            e = "-" if r["e"] is None else f"{r['e']:.3f}"
            log(f"{r['P']:2d} {r['b']:3d} {r['t_step_ms']:8.2f} {r['t_step_ns_ms']:9.2f} "
                f"{r['X']:9.1f} {r['S']:6.3f} {r['E']:6.3f} {e:>7s} {r['c']:7.3f}")
        log("\nРозкид X за повторами:")
        for r in rows:
            log(f"  P={r['P']}: " + ", ".join(f"{x:.0f}" for x in r["X_runs"]))
        cm.save_json("step3_summary", {"B": cm.B, "rows": rows})

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            Ps = [r["P"] for r in rows]
            fig, ax = plt.subplots(figsize=(6, 4.2))
            ax.plot(Ps, [r["X"] for r in rows], "o-", label="Виміряна X(P)")
            ax.plot(Ps, [P * X1 for P in Ps], "--", label="Ідеальна P·X(1)")
            ax.set_xlabel("Кількість процесів P")
            ax.set_ylabel("Пропускна здатність X, прикл./с")
            ax.set_xticks(Ps)
            ax.set_title(f"Strong scaling, B = {cm.B}")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            png = cm.RESULTS_DIR / "step3_strong_scaling.png"
            fig.savefig(png, dpi=200)
            log(f"\nГрафік записано: {png}")
        except ImportError:
            log("\nmatplotlib не встановлено: графік пропущено (pip install matplotlib)")
        log(f"Підсумок записано: {cm.RESULTS_DIR / 'step3_summary.json'}")
    finally:
        log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="перезаписати наявні результати")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if not args.analyze_only:
        launch_all(args.repeats, args.force)
    analyze()


if __name__ == "__main__":
    main()