# -*- coding: utf-8 -*-
"""
17 个实例全量判据：现有 λ 下，「全局最优是否可行」的必要条件检验。
判据：从认证最优排列丢掉任意 1 个赋值后，能量是否低于 E(最优)。
若低于 → 该 HUBO 的全局最优不可行 → 任何正确求解器都只会返回不可行点。
"""
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")

from hubo_solver import hubo_energy                              # noqa: E402
from qap_hubo import (INSTANCES, QAP_DIR, build_qap_hubo,        # noqa: E402
                      parse_dat, parse_sln, qap_obj, x_of_perm)

print("%-9s %-3s %-11s %-11s %-14s %-14s %-9s %s"
      % ("实例", "n", "OPT", "λ_旧", "E(最优)", "min E(丢1格)", "相对最优", "判据"))
n_bad = 0
for name, opt in INSTANCES.items():
    n, A, B = parse_dat(os.path.join(QAP_DIR, name + ".dat"))
    sobj, perm = parse_sln(os.path.join(QAP_DIR, name + ".sln"))
    if abs(qap_obj(A, B, perm) - sobj) > 1e-6:
        perm = np.argsort(perm)
    hb = build_qap_hubo(A, B)
    x = x_of_perm(perm, hb["n_total"])
    E_opt = hubo_energy(hb["terms"], hb["const"], x)
    ok_enc = abs(E_opt - opt) < 1e-6
    Ed = np.inf
    for i in range(n):
        y = x.copy()
        y[i * n + perm[i]] = 0
        Ed = min(Ed, hubo_energy(hb["terms"], hb["const"], y))
    bad = Ed < E_opt - 1e-6
    n_bad += bad
    print("%-9s %-3d %-11.6g %-11.6g %-14.8g %-14.8g %-9s %s"
          % (name, n, opt, hb["lam"], E_opt, Ed,
             "%+.3f%%" % ((Ed - E_opt) / E_opt * 100),
             ("编码OK" if ok_enc else "编码错!") +
             (" | 全局最优不可行" if bad else " | 局部达标")))
print("\n合计：%d/17 实例的全局最优不可行（λ 不足）" % n_bad)
