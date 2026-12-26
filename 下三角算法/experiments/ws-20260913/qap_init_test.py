# -*- coding: utf-8 -*-
"""
补测：λ 抬到「必要判据达标」后，单点翻转 SA 从「不可行随机点」vs
「可行随机排列」出发，差别有多大。用来判断修复该改 λ 还是同时改初始化/邻域。
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")

from hubo_classic import HuboModel                        # noqa: E402
from qap_hubo import (INSTANCES, QAP_DIR, build_qap_hubo,  # noqa: E402
                      feasible_rows, parse_dat, qap_obj, x_of_perm)

BUDGET = 40.0


def sa_run(m, budget, seed, x0=None, n_chain=6000):
    rng = np.random.RandomState(seed)
    t0 = time.time()
    T0 = max(float(np.mean(np.abs(m.coefs))) if m.coefs.size else 1.0, 1.0)
    T1 = 1e-6
    best_x, best_E = np.zeros(m.n, dtype=np.int8), np.inf
    n_restart = 0
    while time.time() - t0 < budget:
        x = (x0.copy() if x0 is not None
             else (rng.rand(m.n) < 0.5).astype(np.int8))
        E = m.energy(x)
        bx, bE = x.copy(), E
        for step in range(n_chain):
            if (step & 255) == 0 and time.time() - t0 > budget:
                break
            T = T0 * (T1 / T0) ** (step / max(n_chain - 1, 1))
            i = int(rng.randint(m.n))
            g = m.g_i(x, i)
            dE = (1 - 2 * int(x[i])) * g
            if dE <= 0.0 or rng.rand() < np.exp(-dE / max(T, 1e-300)):
                x[i] = 1 - x[i]
                E += dE
                if E < bE - 1e-12:
                    bE, bx = E, x.copy()
        n_restart += 1
        if bE < best_E - 1e-12:
            best_E, best_x = bE, bx
    return best_x, best_E, n_restart


def lam_ij(A, B):
    rA = np.abs(A).sum(axis=1)
    cB = np.abs(B).sum(axis=0)
    return float((rA[:, None] * cB[None, :]).max())


for name in ("nug20", "had20", "nug24"):
    opt = INSTANCES[name]
    n, A, B = parse_dat(os.path.join(QAP_DIR, name + ".dat"))
    lam = lam_ij(A, B)
    hb = build_qap_hubo(A, B, lam=lam)
    m = HuboModel(hb["terms"], hb["const"], hb["n_total"])
    rng = np.random.RandomState(7)
    perm0 = rng.permutation(n)
    x0 = x_of_perm(perm0, hb["n_total"])
    print("=" * 74)
    print("%s n=%d OPT=%.6g λ=%.6g  可行起点 obj=%.6g"
          % (name, n, opt, lam, qap_obj(A, B, perm0)))
    for tag, xinit, chain in (("随机点/链6000", None, 6000),
                              ("可行排列/链6000", x0, 6000),
                              ("可行排列/链60000", x0, 60000)):
        bx, bE, nr = sa_run(m, BUDGET, 42, x0=xinit, n_chain=chain)
        rs = feasible_rows(bx, n)
        feas = bool((rs == 1).all())
        if feas:
            pp = np.array([int(np.argmax(bx[i * n:(i + 1) * n]))
                           for i in range(n)])
            print("  %-16s 可行 gap=%+.3f%% 重启=%d"
                  % (tag, (qap_obj(A, B, pp) - opt) / opt * 100, nr))
        else:
            print("  %-16s 不可行 违%d行 E=%.6g 重启=%d"
                  % (tag, int((rs != 1).sum()), bE, nr))
