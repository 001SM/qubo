# -*- coding: utf-8 -*-
"""
验证「把 λ 换成安全下界」后，经典求解器能否找到可行解（小预算 30s）。
对比 λ_旧=2cmax 与 λ_安全=max(单设施行损失, 单位置列损失)。
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")

from hubo_classic import HuboModel, SOLVER_FN          # noqa: E402
from qap_hubo import (INSTANCES, QAP_DIR, build_qap_hubo,  # noqa: E402
                      feasible_rows, parse_dat, qap_obj)
from qap_diag import safe_lambda                        # noqa: E402

BUDGET = 20.0
NAMES = ["nug20", "had20"]

for name in NAMES:
    opt = INSTANCES[name]
    n, A, B = parse_dat(os.path.join(QAP_DIR, name + ".dat"))
    lam_old = build_qap_hubo(A, B)["lam"]
    lam_new = safe_lambda(A, B)
    print("=" * 74)
    print("%s n=%d OPT=%.6g  λ_旧=%.4g  λ_安全=%.4g" % (name, n, opt, lam_old, lam_new))
    for tag, lam in (("λ_旧", lam_old), ("λ_安全", lam_new)):
        hb = build_qap_hubo(A, B, lam=lam)
        m = HuboModel(hb["terms"], hb["const"], hb["n_total"])
        line = []
        for solver in ("greedy", "sa", "ils"):
            res = SOLVER_FN[solver](m, BUDGET, 42)
            x = np.asarray(res["best_x"], dtype=np.int8)
            rs = feasible_rows(x, n)
            feas = bool((rs == 1).all())
            if feas:
                perm = np.array([int(np.argmax(x[i * n:(i + 1) * n]))
                                 for i in range(n)])
                obj = qap_obj(A, B, perm)
                g = (obj - opt) / opt * 100
                line.append("%s:可行 gap=%+.2f%%" % (solver, g))
            else:
                nbad = int((rs != 1).sum())
                line.append("%s:不可行(违%d行)" % (solver, nbad))
        print("   %-7s %s" % (tag, " | ".join(line)))
