# -*- coding: utf-8 -*-
"""
λ 标定对比：找出「够用」的罚权规则。
候选：
  A: 2·cmax                      （当前管线，MIPLIB 规则直接搬用）
  B: n·cmax                      （补上 n 这个量纲因子）
  C: max_{i,j} (Σ_k|A_ik|·Σ_l|B_jl|)          （单设施×单位置 上界）
  D: max(Σ_k|A_ik|)·max(Σ_l|B_jl|)            （行/列极值上界，更松）
判据：
  ① 从最优解丢 1 个赋值后 E 是否仍 >= E(最优)（必要条件）
  ② 40s greedy/SA 能否找到可行解及 gap
"""
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")

from hubo_classic import HuboModel, SOLVER_FN                     # noqa: E402
from hubo_solver import hubo_energy                              # noqa: E402
from qap_hubo import (INSTANCES, QAP_DIR, build_qap_hubo,        # noqa: E402
                      feasible_rows, parse_dat, parse_sln, qap_obj,
                      x_of_perm)

NAMES = [n for n in ("nug12", "nug18", "nug20", "had20") if n]


def cand_lams(A, B, cmax, n):
    rA = np.abs(A).sum(axis=1)          # Σ_k |A_ik|
    cA = np.abs(A).sum(axis=0)
    rB = np.abs(B).sum(axis=1)
    cB = np.abs(B).sum(axis=0)
    return [
        ("A 2cmax", 2.0 * cmax),
        ("B n·cmax", float(n) * cmax),
        ("C i,j上界", float((rA[:, None] * cB[None, :]).max())),
        ("D 行/列极值", float(max(rA.max() * cB.max(), cA.max() * rB.max()))),
    ]


for name in NAMES:
    opt = INSTANCES[name]
    n, A, B = parse_dat(os.path.join(QAP_DIR, name + ".dat"))
    sobj, perm = parse_sln(os.path.join(QAP_DIR, name + ".sln"))
    if abs(qap_obj(A, B, perm) - sobj) > 1e-6:
        perm = np.argsort(perm)
    hb0 = build_qap_hubo(A, B)
    print("=" * 78)
    print("%s n=%d OPT=%.6g cmax=%.4g" % (name, n, opt, hb0["cmax"]))
    for label, lam in cand_lams(A, B, hb0["cmax"], n):
        hb = hb0 if abs(lam - hb0["lam"]) < 1e-12 else build_qap_hubo(A, B, lam=lam)
        x = x_of_perm(perm, hb["n_total"])
        E_opt = hubo_energy(hb["terms"], hb["const"], x)
        E_drop = min(
            hubo_energy(hb["terms"], hb["const"],
                        np.where(np.arange(hb["n_total"]) == i * n + perm[i],
                                 0, x).astype(np.int8))
            for i in range(n))
        ok1 = E_drop >= E_opt - 1e-6
        m = HuboModel(hb["terms"], hb["const"], hb["n_total"])
        res = SOLVER_FN["sa"](m, 40.0, 42)
        xx = np.asarray(res["best_x"], dtype=np.int8)
        rs = feasible_rows(xx, n)
        feas = bool((rs == 1).all())
        if feas:
            pp = np.array([int(np.argmax(xx[i * n:(i + 1) * n]))
                           for i in range(n)])
            gap = (qap_obj(A, B, pp) - opt) / opt * 100
            s2 = "SA可行 gap=%+.2f%%" % gap
        else:
            s2 = "SA不可行(违%d行) E=%.6g" % (int((rs != 1).sum()), res["best_E"])
        print("  λ=%-9.4g (%-10s) 丢1格 E=%.8g vs 最优 %.8g → %-8s | %s"
              % (lam, label, E_drop, E_opt,
                 "达标" if ok1 else "低于最优", s2))
