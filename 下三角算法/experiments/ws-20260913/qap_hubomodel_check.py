# -*- coding: utf-8 -*-
"""
决定性诊断：HuboModel（求解器实际用的扁平化能量/ΔE）与 hubo_energy（参考实现）
在 QAP HUBO 上是否一致；以及最终解的能量分解（目标 + 罚项）。
"""
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")

from hubo_classic import HuboModel, SOLVER_FN                     # noqa: E402
from hubo_solver import hubo_energy                              # noqa: E402
from qap_hubo import (INSTANCES, QAP_DIR, build_qap_hubo,        # noqa: E402
                      feasible_rows, parse_dat, qap_obj)

name = "nug20"
n, A, B = parse_dat(os.path.join(QAP_DIR, name + ".dat"))
hb = build_qap_hubo(A, B)
m = HuboModel(hb["terms"], hb["const"], hb["n_total"])
terms, const = hb["terms"], hb["const"]
print("%s: n=%d 变量=%d 项=%d λ=%.6g OPT=%.6g"
      % (name, n, hb["n_total"], len(terms), hb["lam"], INSTANCES[name]))

# ① energy 一致性
rng = np.random.RandomState(0)
bad = 0
for t in range(200):
    x = (rng.rand(m.n) < 0.5).astype(np.int8)
    a = m.energy(x)
    b = hubo_energy(terms, const, x)
    if abs(a - b) > 1e-6 * max(1.0, abs(b)):
        bad += 1
        if bad <= 3:
            print("  energy 不一致: HuboModel=%.10g 参考=%.10g" % (a, b))
print("① energy 一致性：200 个随机点，不一致 %d 个" % bad)

# ② delta_all 与原能量做有限差分
bad2 = 0
maxrel = 0.0
for t in range(30):
    x = (rng.rand(m.n) < 0.5).astype(np.int8)
    E0 = m.energy(x)
    d = m.delta_all(x)
    for i in rng.choice(m.n, size=min(8, m.n), replace=False):
        y = x.copy()
        y[i] = 1 - y[i]
        fd = m.energy(y) - E0
        denom = max(1.0, abs(E0))
        if abs(fd - d[i]) > 1e-6 * denom:
            bad2 += 1
            if bad2 <= 3:
                print("  ΔE 不一致 i=%d delta=%.10g 差分=%.10g" % (i, d[i], fd))
        maxrel = max(maxrel, abs(fd - d[i]) / denom)
print("② delta_all 一致性：30×8 次翻转，不一致 %d 个（最大相对差 %.3g）"
      % (bad2, maxrel))

# ③ 解的能量分解
def decompose(x):
    X = x[:n * n].reshape(n, n).astype(np.int64)
    obj = 0.0
    for i in range(n):
        for k in range(n):
            if i == k:
                continue
            rows_i = np.nonzero(X[i])[0]
            rows_k = np.nonzero(X[k])[0]
            if len(rows_i) and len(rows_k):
                obj += float(A[i, k] * B[np.ix_(rows_i, rows_k)].sum())
    for i in range(n):
        r = np.nonzero(X[i])[0]
        if len(r):
            obj += float((A[i, i] * B[np.ix_(r, r)].diagonal()).sum())
    rs = feasible_rows(x, n)
    viol = int((rs != 1).sum())
    return obj, viol, rs

for solver in ("greedy", "sa", "ils"):
    res = SOLVER_FN[solver](m, 20.0, 42)
    x = np.asarray(res["best_x"], dtype=np.int8)
    E = res["best_E"]
    Ey = m.energy(x)
    obj, viol, rs = decompose(x)
    x0 = np.zeros(m.n, dtype=np.int8)
    print("③ %-7s E=%.8g (自评 %.8g) 目标部分=%.6g 违约行=%d 目标+罚=%s "
          "| E(全零)=%.6g | 行和分布=%s"
          % (solver, E, Ey, obj, viol,
             ("%.6g" % (obj + hb["lam"] * viol)) if viol else "-",
             m.energy(x0), dict(zip(*np.unique(rs, return_counts=True)))))
