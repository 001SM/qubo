# -*- coding: utf-8 -*-
"""
扫描 MIPLIB 实例的约束特征，判断哪些行能用"超立方体下三角（e_{C+1}）"精确编码
================================================================================
对每行做符号归一化（负系数变量取补），统计：
  - 系数取值集合（是否全为 +-1）
  - 基数化后的右端 C'（决定张量阶数 C'+1）
  - e_{C'+1} 的项数 C(n_row, C'+1)（决定规模是否可接受）
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
import miplib_sa_test as core  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CASES = [
    ("ramos3", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("supportcase30", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("circ10-3", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("sorrell7", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("f2000", r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("pb-gfrd-pnc", r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("ex1010-pi", r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("d20200", r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("t1722", r"D:\玻色\下三角算法\tests\miplib_run2"),
]


def comb_safe(a, b):
    from math import comb
    if b < 0 or b > a:
        return 0
    try:
        return comb(a, b)
    except Exception:
        return 10 ** 18


def main():
    print("=" * 100)
    print("%-18s %-7s %-6s %-16s %-10s %-22s %s"
          % ("实例", "n", "m", "系数取值", "全±1行占比", "基数化右端 C' (p50/p90/max)",
             "e_{C'+1} 项数 p50/max"))
    print("-" * 100)
    for name, d in CASES:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            print("%-18s 文件缺失 %s" % (name, p))
            continue
        inst = core.Instance(name, p)
        ri, ci, av = inst.ri_r, inst.ci_r, inst.av_r
        rs = np.searchsorted(ri, np.arange(inst.m))
        re_ = np.searchsorted(ri, np.arange(inst.m), side="right")

        coef_vals = set()
        all_pm1 = 0
        rows_total = 0
        cps, sizes = [], []
        for r in range(inst.m):
            s, e = rs[r], re_[r]
            if e <= s:
                continue
            vals = av[s:e]
            lo, hi = inst.lb[r], inst.ub[r]
            lo_f, hi_f = np.isfinite(lo), np.isfinite(hi)
            coef_vals.update(np.round(vals, 9).tolist())
            nrow = e - s
            pm1 = bool(np.all(np.isclose(np.abs(vals), 1.0)))
            if pm1:
                all_pm1 += 1
            rows_total += 1
            # 基数化：负系数变量取补 y=1-x，右端加上 |负系数| 之和
            nneg = int((vals < 0).sum())
            if hi_f:
                cp = int(round(hi + nneg))
                cps.append(cp)
                sizes.append(comb_safe(nrow, cp + 1))
            if lo_f and not (lo_f and hi_f and abs(hi - lo) < 1e-12):
                cp2 = int(round((float(np.maximum(vals, 0).sum()) - lo)))
                cps.append(cp2)
                sizes.append(comb_safe(nrow, cp2 + 1))
        cv = sorted(coef_vals)
        cvs = "{" + ",".join("%g" % v for v in cv[:6]) + ("..." if len(cv) > 6 else "") + "}"
        cps = np.array(cps) if cps else np.array([0])
        sizes = np.array(sizes, dtype=float) if sizes else np.array([0.0])
        print("%-18s %-7d %-6d %-16s %-10.3f %-22s %s"
              % (name, inst.n, inst.m, cvs, all_pm1 / max(1, rows_total),
                 "%.0f / %.0f / %.0f" % (np.percentile(cps, 50), np.percentile(cps, 90), cps.max()),
                 "%.3g / %.3g" % (np.percentile(sizes, 50), sizes.max())))
    print("=" * 100)
    print("说明：C' 是符号归一化后的基数化右端（张量阶数 = C'+1）；")
    print("      项数 = C(n_row, C'+1)，p50/max 是逐行统计的中位/最大项数。")


if __name__ == "__main__":
    main()
