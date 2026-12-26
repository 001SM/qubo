# -*- coding: utf-8 -*-
"""
合成 QUBO 走通 Kaiwu：经典 SA vs numpy 穷举，对照能量，验证 SDK 可用与适配层正确。

用法：.venv/Scripts/python.exe demo_synthetic.py
真机/经典 solve 需要 license：先 set KAIWU_USER_ID / KAIWU_SDK_CODE 再跑。
"""
import sys
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import kaiwu_adapter as ka


def make_random_qubo(n=8, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.uniform(-1, 1, n)
    Q = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.6:
                Q[i, j] = rng.uniform(-1, 1)
    return {"h": h, "Q": Q, "const": float(rng.uniform(-1, 1)), "n_total": n}


def brute_qubo(q):
    n = int(q["n_total"])
    best = None
    bestx = None
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        e = ka.qubo_energy(q, x)
        if best is None or e < best:
            best, bestx = e, x
    return bestx.astype(int), best


def main():
    n = 8
    q = make_random_qubo(n, seed=0)

    print("== 自检 1：QUBO <-> Ising 能量在全 2^n 赋值上逐点一致 ==")
    J, hh, off = ka.qubo_to_ising(q)
    worst = 0.0
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        s = 2 * x - 1
        e_q = ka.qubo_energy(q, x)
        e_i = ka.ising_energy(J, hh, off, s)
        worst = max(worst, abs(e_q - e_i))
    print("  逐点最大差 = %.3e  %s" % (worst, "(PASS)" if worst < 1e-9 else "(FAIL)"))

    bx, be = brute_qubo(q)
    print("  numpy 穷举最优 = %.6f @ %s" % (be, "".join(map(str, bx))))

    print("== Kaiwu 经典 SA ==")
    if not ka.init_license_from_env():
        print("  未提供 KAIWU_USER_ID / KAIWU_SDK_CODE，跳过（Kaiwu solve 需要 license）。")
        print("  在 platform.qboson.com 拿到 user_id/sdk_code 后：")
        print("    set KAIWU_USER_ID=xxx && set KAIWU_SDK_CODE=xxx && .venv/Scripts/python demo_synthetic.py")
    else:
        try:
            sx, so = ka.solve_qubo_classical(q, method="sa", size_limit=20,
                                             iterations_per_t=50)
            print("  Kaiwu SA 目标 = %.6f @ %s" % (so, "".join(map(str, sx))))
            print("  与穷举最优差 = %.6f" % (so - be))
        except Exception as e:
            print("  Kaiwu SA 调用失败:", repr(e))

    print("== 真机（CIM）入口 ==")
    print("  有 license 后调 ka.submit_cim_qubo(q, task_name=..., wait=True)")


if __name__ == "__main__":
    main()
