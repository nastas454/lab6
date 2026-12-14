
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CON = os.path.join(RES, "console")
TRAIN = os.path.join(HERE, "step5_train.py")
P, PORT = 4, 29500
K_C, S_F = 20, 50
os.makedirs(CON, exist_ok=True)


def rm(*names):
    for n in names:
        p = os.path.join(RES, n)
        if os.path.exists(p):
            os.remove(p)


GRACE = 60
LIMIT = 1200
KILLED_AT = None


_LAST_SIGINT = [0.0]


def _sigint(signum, frame):
    now = time.time()
    try:
        age = now - os.path.getmtime(os.path.join(RES, "step5_fail_marker.json"))
    except OSError:
        age = None
    twice = now - _LAST_SIGINT[0] < 3
    _LAST_SIGINT[0] = now
    if age is not None and age < 120 and not twice:
        return
    raise KeyboardInterrupt


def port_busy(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        return sk.connect_ex(("127.0.0.1", port)) == 0


def last_step(mode):
    p = os.path.join(RES, f"step5_{mode}_losses.jsonl")
    try:
        with open(p, "rb") as fh:
            lines = fh.read().splitlines()
        return json.loads(lines[-1])["step"] if lines else 0
    except (OSError, ValueError, KeyError):
        return 0


def kill_tree(proc):
    for _ in range(3):
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                proc.kill()
            proc.wait()
            return
        except KeyboardInterrupt:
            continue


def torchrun(mode, port, max_restarts, out_name, watch=False):

    global KILLED_AT
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc_per_node={P}",
           f"--max-restarts={max_restarts}", "--rdzv-backend=static", "--master-addr=127.0.0.1",
           f"--master-port={port}", "--node-rank=0", TRAIN]
    print("Запуск:", " ".join(cmd[2:]), flush=True)
    if port_busy(port):
        sys.exit(f"Порт {port} зайнятий")
    print("  Старт 4 процесів", flush=True)
    env = dict(os.environ, STEP5_MODE=mode, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    out = os.path.join(CON, out_name)
    marker = os.path.join(RES, "step5_fail_marker.json")
    events = os.path.join(RES, "step5_fail_events.json")
    t0, seen, hung, last_print = time.time(), None, False, 0.0
    hb, hb_step, hb_change, shown_tail = 0.0, -1, time.time(), False
    with open(out, "w", encoding="utf8") as f:
        extra = {"creationflags": 0x08000000} if os.name == "nt" else {}
        proc = subprocess.Popen(cmd, env=env, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, **extra)
        try:
            while proc.poll() is None:
                if time.time() - hb > 10:
                    hb = time.time()
                    st = last_step(mode)
                    if st != hb_step:
                        hb_step, hb_change = st, hb
                    print(f"  [{hb - t0:5.0f} с] виконано кроків: {st}", flush=True)
                    if hb - hb_change > 90 and not shown_tail and not (seen and not os.path.exists(events)):
                        shown_tail = True
                        try:
                            tail = open(out, encoding="utf8", errors="replace").read()[-1500:]
                            print("  прогрес зупинився на 90 с, кінець виводу torchrun:\n" + tail, flush=True)
                        except OSError:
                            pass
                if watch and seen is None and os.path.exists(marker):
                    seen = time.time()
                    print("  відмова зафіксована, чекаємо на перезапуск torchrun...", flush=True)
                if watch and seen and not os.path.exists(events) and time.time() - last_print > 10:
                    last_print = time.time()
                    print(f"  очікування {last_print - seen:.0f} с з {GRACE} с (не переривайте скрипт)", flush=True)
                if watch and seen and not os.path.exists(events) and time.time() - seen > GRACE:
                    print(f"  torchrun не відновив навчання за {GRACE} с, зупиняємо його", flush=True)
                    f.flush()
                    try:
                        tail = open(out, encoding="utf8", errors="replace").read()[-1500:]
                        print("  --- кінець виводу torchrun ---\n" + tail + "\n  ---", flush=True)
                    except OSError:
                        pass
                    kill_tree(proc)
                    KILLED_AT = time.time()
                    hung = True
                    break
                if time.time() - t0 > LIMIT:
                    kill_tree(proc)
                    sys.exit(f"Запуск перевищив {LIMIT} с, див. {out}")
                time.sleep(0.2)
        except KeyboardInterrupt:
            kill_tree(proc)
            f.flush()
            try:
                txt = open(out, encoding="utf8", errors="replace").read()
                print(f"\n--- вивід torchrun ({out}), останні 3500 символів ---\n{txt[-3500:]}\n---", flush=True)
            except OSError:
                pass
            raise
    rc = proc.returncode
    print(f"  torchrun завершився, код {rc} (вивід: {out})", flush=True)
    return rc, hung


def read_losses(path):
    allv, last = {}, {}
    with open(path, encoding="utf8") as f:
        for line in f:
            d = json.loads(line)
            allv.setdefault(d["step"], []).append(d["loss"])
            last[d["step"]] = d["loss"]
    return allv, last


def main():
    signal.signal(signal.SIGINT, _sigint)
    if "--skip-base" not in sys.argv:
        rm("step5_base_losses.jsonl", "step5_base_final.json", "step5_base_events.json")
        if torchrun("base", PORT, 0, "step5_base.txt")[0] != 0:
            sys.exit("Еталонний прогін завершився з помилкою, див. results/console/step5_base.txt")

    rm("step5_fail_losses.jsonl", "step5_fail_final.json", "step5_fail_events.json",
       "step5_fail_ckpt.pt", "step5_fail_ckpt.pt.tmp", "step5_fail_marker.json")
    rc, hung = torchrun("fail", PORT, 1, "step5_torchrun.txt", watch=True)
    how = "автоматичний перезапуск torchrun (--max-restarts=1)"
    if rc != 0 or hung:
        if not os.path.exists(os.path.join(RES, "step5_fail_marker.json")):
            sys.exit("Помилка не пов'язана з імітованою відмовою, див. results/console/step5_torchrun.txt")
        print(f"torchrun не виконав перезапуск сам: перезапускаємо вручну (порт {PORT + 1})", flush=True)
        rc, _ = torchrun("fail", PORT + 1, 0, "step5_restart.txt")
        how = ("повторний запуск torchrun скриптом (torchrun " +
               ("завис після відмови і був знятий" if hung else "завершився без перезапуску") + ")")
        if rc != 0:
            sys.exit("Повторний запуск не вдався, див. results/console/step5_restart.txt")

    marker = json.load(open(os.path.join(RES, "step5_fail_marker.json"), encoding="utf8"))
    ev = json.load(open(os.path.join(RES, "step5_fail_events.json"), encoding="utf8"))
    fin = json.load(open(os.path.join(RES, "step5_fail_final.json"), encoding="utf8"))
    base = json.load(open(os.path.join(RES, "step5_base_final.json"), encoding="utf8"))
    fa, fl = read_losses(os.path.join(RES, "step5_fail_losses.jsonl"))
    _, bl = read_losses(os.path.join(RES, "step5_base_losses.jsonl"))

    done = marker["steps_done"]
    ck = ev["restored_from_step"]
    redone = list(range(ck + 1, done + 1))
    t_f, t_c, t_r_end = marker["t_f"], ev["t_c"], ev["t_first_step_after_restore"]
    t_fc, t_r = t_f - t_c, t_r_end - t_f
    t_lost = t_fc + t_r

    steps = sorted(set(fl) & set(bl))
    max_all = max(abs(fl[s] - bl[s]) for s in steps)
    d_redo = max((abs(fa[s][-1] - fa[s][0]) for s in redone if len(fa[s]) > 1), default=0.0)

    lines = []
    w = lines.append
    w("== Відмова і відновлення ==")
    w(f"  спосіб перезапуску: {how}")
    w(f"  відмова на початку кроку {S_F} (rank {marker['rank']}), виконано кроків до відмови: {done}")
    w(f"  остання контрольна точка перед відмовою: крок {ck}")
    w(f"  кроків виконано повторно: {len(redone)} (кроки {redone[0]}-{redone[-1]})")
    w(f"  t_f - t_c = {t_fc:.3f} с; t_r = {t_r:.3f} с (перший крок після відновлення: крок {ev['first_step_after_restore']})")
    w(f"  t_lost = {t_lost:.3f} с")
    if KILLED_AT:
        wait = KILLED_AT - t_f
        w(f"  з них очікування на перезапуск torchrun до його зупинки: {wait:.1f} с; "
          f"t_r без цього очікування: {t_r - wait:.3f} с")
    w("")
    w("== Порівняння втрат з прогоном без відмови ==")
    w(f"  кроків у прогоні з відмовою: {len(fl)}, без відмови: {len(bl)}, пропущених: {len(set(bl) - set(fl))}")
    w(f"  найбільша різниця втрат за всі кроки: {max_all:.3e}")
    w(f"  різниця втрат на повторно виконаних кроках (до і після відмови): {d_redo:.3e}")
    w("")
    win = list(range(S_F - 2, S_F + 3))
    w("  " + "Крок".ljust(24) + "".join(f"{s:>10}" for s in win))
    w("  " + "З відмовою".ljust(24) + "".join(f"{fl[s]:>10.4f}" for s in win))
    w("  " + "Без відмови".ljust(24) + "".join(f"{bl[s]:>10.4f}" for s in win))
    w("  " + "Різниця".ljust(24) + "".join(f"{abs(fl[s]-bl[s]):>10.1e}" for s in win))
    w("")
    w(f"  ACC: з відмовою {fin['acc']:.4f}, без відмови {base['acc']:.4f}")
    w(f"  AUC: з відмовою {fin['auc']:.4f}, без відмови {base['auc']:.4f}")
    w(f"  всього кроків {fin['total_steps']}")
    w("")
    w("Таблиця 6. Відмова і відновлення")
    w(f"  K_c = {K_C}, s_f = {S_F}, крок останньої контрольної точки = {ck}, "
      f"повторно кроків = {len(redone)}, t_lost = {t_lost:.2f} с")

    worst = max(steps, key=lambda s: abs(fl[s] - bl[s]))
    w(f"  (найбільша різниця втрат на кроці {worst}: {abs(fl[worst]-bl[worst]):.3e})")

    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(RES, "step5_summary.json"), "w", encoding="utf8") as f:
        json.dump({"how": how, "steps_done": done, "ckpt_step": ck, "redone": len(redone),
                   "t_f_minus_t_c": t_fc, "t_r": t_r, "t_lost": t_lost,
                   "max_loss_diff": max_all, "worst_step": worst, "d_redo": d_redo,
                   "acc_fail": fin["acc"], "acc_base": base["acc"],
                   "auc_fail": fin["auc"], "auc_base": base["auc"]}, f, ensure_ascii=False, indent=1)
    print(f"\nПідсумок записано: {os.path.join(RES, 'step5_summary.json')}")


if __name__ == "__main__":
    main()