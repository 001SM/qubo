# -*- coding: utf-8 -*-
"""qap_solvers 自检：swap 增量公式 / 状态维护 / 罚项恒 0 / 小实例求解"""
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
from qap_solvers import PermState, _one_delta, pi_to_x, QAP_SOLVER_FN   # noqa
from qap_hubo import INSTANCES, QAP_DIR, parse_dat, qap_obj, \
    build_qap_hubo, x_of_perm, feasible_rows, lam_rule, preflight        # noqa
from hubo_classic import HuboModel                                       # noqa

rng = np.random.RandomState(7)
print("=== A. swap 增量公式（随机一般矩阵，含非对称）===")
maxerr = 0.0
for trial in range(8):
    n = int(rng.randint(4, 10))
    A = rng.randint(-5, 20, size=(n, n)).astype(float)
    B = rng.randint(-5, 20, size=(n, n)).astype(float)
    if trial % 2 == 0:                       # 一半转成对称
        A = (A + A.T) / 2
        B = (B + B.T) / 2
    pi = rng.permutation(n)
    s = PermState(A, B, pi)
    D = s.delta_all()
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            p2 = pi.copy()
            p2[a], p2[b] = p2[b], p2[a]
            ref = qap_obj(A, B, p2) - qap_obj(A, B, pi)
            e1 = abs(D[a, b] - ref)
            e2 = abs(_one_delta(s, a, b) - ref)
            maxerr = max(maxerr, e1, e2)
    # 执行若干 swap 后状态是否仍自洽
    for _ in range(5):
        a, b = rng.choice(n, 2, replace=False)
        s.swap(a, b)
        D2 = s.delta_all()
        assert abs(s.obj - qap_obj(A, B, s.pi)) < 1e-6
        assert abs((A * B[np.ix_(s.pi, s.pi)]).sum() - s.obj) < 1e-6
        for aa in range(n):
            pass
        # 抽查 D2 数项
        for _k in range(4):
            a2, b2 = rng.choice(n, 2, replace=False)
            p3 = s.pi.copy(); p3[a2], p3[b2] = p3[b2], p3[a2]
            maxerr = max(maxerr, abs(D2[a2, b2] -
                                     (qap_obj(A, B, p3) - s.obj)))
print("  最大误差 = %.3e" % maxerr, "→", "通过" if maxerr < 1e-6 else "失败")

print("\n=== B. HUBO 一致性 + λ 自检（17 实例）===")
print("%-9s %-10s %-12s %-12s %-10s %-10s %s"
      % ("实例", "OPT", "E(π*)", "λ", "E(0)/OPT", "丢1格/OPT", "自检"))
allok = True
for nm, opt in INSTANCES.items():
    n, A, B = parse_dat(f"{QAP_DIR}\\{nm}.dat")
    _, perm = __import__("qap_hubo").parse_sln(f"{QAP_DIR}\\{nm}.sln")
    if abs(qap_obj(A, B, perm) - opt) > 1e-6:
        perm = np.argsort(perm)
    hb = build_qap_hubo(A, B)
    mm = HuboModel(hb["terms"], hb["const"], hb["n_total"])
    ok, info = preflight(A, B, mm, perm, hb["lam"], hb["n_total"],
                         n_sample=80, seed=1)
    allok &= ok
    print("%-9s %-10.6g %-12.6g %-12.6g %-10.3f %-10.3f %s"
          % (nm, opt, info["E_opt"], hb["lam"],
             info["E_zero"] / opt, info["drop1_min"] / opt,
             "通过" if ok else "失败(丢1格坏%d 不可行采样坏%d 可行采样坏%d)"
             % (info["drop1_bad"], info["samp_bad"], info["samp_feas_bad"])))
print("全部实例自检：", "通过" if allok else "存在失败")

print("\n=== C. 排列求解器小实例冒烟（nug12/nug14/had20，30s）===")
for nm in ("nug12", "nug14", "had20"):
    opt = INSTANCES[nm]
    n, A, B = parse_dat(f"{QAP_DIR}\\{nm}.dat")
    hb = build_qap_hubo(A, B)
    mm = HuboModel(hb["terms"], hb["const"], hb["n_total"])
    ctx = dict(n=n, n_total=hb["n_total"], A=A, B=B)
    for solver in ("greedy", "sa", "tabu", "ils"):
        t = time.time()
        r = QAP_SOLVER_FN[solver](mm, 30.0, 42, ctx)
        x = np.asarray(r["best_x"], dtype=np.int8)
        rs = feasible_rows(x, n)
        E_m = float(mm.energy(x))
        dE = abs(E_m - r["best_E"])
        print("  %-6s %-6s obj=%-10.6g gap=%+7.3f%% 可行=%s |E-obj|=%.2e "
              "翻转=%d 重启=%d t=%.1fs"
              % (nm, solver, r["best_E"], (r["best_E"] - opt) / opt * 100,
                 bool((rs == 1).all()), dE, r["n_flip"], r["n_restart"],
                 time.time() - t))
