# -*- coding: utf-8 -*-
"""
规模试点：大子问题 HUBO 构建可行性统计
=================================================
对 5 实例 × 6 规模档 × seed 构建大子问题 HUBO（不二次化），
统计 n / 行数 / 项数 / 最高阶 / 构建时间 / ΔE 平均扫描代价，
为一周量级经典求解器对比确定规模参数。
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import miplib_sa_test as core                     # noqa: E402
from hubo_build import build_hybrid_hubo          # noqa: E402
from hubo_solver import build_adj                 # noqa: E402
from verify_simplex_small import extract_sub       # noqa: E402

CASES = [
    ("sorrell7",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("f2000",      r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("circ10-3",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("d20200",     r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("ex1010-pi",  r"D:\玻色\下三角算法\tests\miplib_run2"),
]
SIZES = (20, 25, 30, 40, 50, 60)


def main():
    print("%-12s %-4s %-4s %-5s %-7s %-8s %-5s %-6s %-9s %-8s %s"
          % ("实例", "mv", "n", "行数", "HUBO变量", "项数", "最高阶",
             "strict/fb", "deg邻接p90", "构建(s)", "备注"))
    for name, d in CASES:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            print("%-12s 文件缺失" % name)
            continue
        inst_full = core.Instance(name, p)
        for mv in SIZES:
            for sd in (1,):
                sub = extract_sub(inst_full, max_vars=mv, seed=sd)
                if sub is None:
                    print("%-12s %-4d sub=None" % (name, mv))
                    continue
                t0 = time.time()
                try:
                    hb = build_hybrid_hubo(sub)
                except Exception as ex:
                    print("%-12s %-4d 构建失败: %s"
                          % (name, mv, repr(ex)[:80]))
                    continue
                tb = time.time() - t0
                adj = build_adj(hb["terms"], hb["n_total"])
                degs = np.array([len(a) for a in adj])
                lens = np.array([len(k) * len(a) for k, a
                                 in zip(hb["terms"].keys(), adj)])
                print("%-12s %-4d %-4d %-5d %-7d %-8d %-5d %-6d %-9.0f %-8.1f n=%d"
                      % (name, mv, sub.n, sub.m, hb["n_total"],
                         hb["stats"]["n_terms"], hb["stats"]["deg_max"],
                         hb["rows_ok"], float(np.percentile(degs, 90)),
                         tb, degs.mean()))
                sys.stdout.flush()


if __name__ == "__main__":
    main()
