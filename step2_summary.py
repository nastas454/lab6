
import json

import common as cm


def load(name):
    with open(cm.RESULTS_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def main():
    log = cm.RunLog("step2_summary")
    try:
        s1 = load("step1_result")
        man = load("step2_manual")
        ddp = load("step2_ddp_sync")
        ns = load("step2_ddp_nosync")
        tr = load("step2_ddp_train")

        t_comm_exp = ddp["t_step_ms"] - ns["t_step_ms"]
        c = t_comm_exp / ddp["t_step_ms"]

        table2 = [
            {"mode": "1 процес, батч B", "t_step_ms": s1["t_step_ms"], "comm_ms": 0.0,
             "comm_fraction": 0.0, "X": s1["X1"]},
            {"mode": "P_max процесів, ручна синхронізація", "t_step_ms": man["t_step_ms"],
             "comm_ms": man["t_sync_ms"], "comm_fraction": man["t_sync_ms"] / man["t_step_ms"],
             "X": man["X"]},
            {"mode": "P_max процесів, DDP", "t_step_ms": ddp["t_step_ms"],
             "comm_ms": t_comm_exp, "comm_fraction": c, "X": ddp["X"]},
            {"mode": "P_max процесів, DDP, no_sync", "t_step_ms": ns["t_step_ms"],
             "comm_ms": 0.0, "comm_fraction": 0.0, "X": ns["X"]},
        ]
        equiv = {
            "max_ratio": man["max_ratio"],
            "weight_sum_diff": man["weight_sum_diff"],
            "acc_1proc": s1["acc_1proc"], "acc_ddp": tr["acc"],
            "auc_1proc": s1["auc_1proc"], "auc_ddp": tr["auc"],
        }

        log("Таблиця 2. Синхронізація градієнтів")
        log(f"{'Режим':40s} {'t_step,мс':>10s} {'обмін,мс':>10s} {'частка':>8s} {'X':>10s}")
        for r in table2:
            log(f"{r['mode']:40s} {r['t_step_ms']:10.2f} {r['comm_ms']:10.2f} "
                f"{r['comm_fraction']:8.3f} {r['X']:10.1f}")
        log(f"\nt_comm,exp = t_step - t_step,ns = {ddp['t_step_ms']:.2f} - {ns['t_step_ms']:.2f} "
            f"= {t_comm_exp:.2f} мс; c = {c:.3f}")
        log("\nПеревірка еквівалентності і якість")
        log(f"  max|g-ḡ|/max|g| = {equiv['max_ratio']:.3e}")
        log(f"  різниця сум ваг після 50 кроків = {equiv['weight_sum_diff']:.3e}")
        log(f"  ACC: 1 процес {equiv['acc_1proc']:.4f}, DDP на {cm.P_MAX} {equiv['acc_ddp']:.4f}")
        log(f"  AUC: 1 процес {equiv['auc_1proc']:.4f}, DDP на {cm.P_MAX} {equiv['auc_ddp']:.4f}")

        cm.save_json("step2_summary", {"table2": table2, "t_comm_exp_ms": t_comm_exp,
                                       "c": c, "equivalence": equiv})
        log(f"\nРезультати записано: {cm.RESULTS_DIR / 'step2_summary.json'}")
    finally:
        log.close()


if __name__ == "__main__":
    main()