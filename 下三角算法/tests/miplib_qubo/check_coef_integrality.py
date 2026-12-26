# -*- coding: utf-8 -*-
"""
系数整数性检查：归一化系数 vs 原始系数
=====================================
超立方体编码要求系数为**正整数**（组合数 C(a_j, m_j) 需要整数副本数）。
本脚本检查：MIPLIB 实例的原始系数是否整数、归一化后是否被破坏。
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
    ("sorrell7", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("ramos3", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("circ10-3", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("f2000", r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("d20200", r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("t1722", r"D:\玻色\下三角算法\tests\miplib_run2"),
]


def main():
    print("=" * 100)
    print("%-12s %-9s %-14s %-14s %-22s %s"
          % ("实例", "行数", "归一化后整数行", "原始系数整数行", "原始系数取值(前6)",
             "说明"))
    print("-" * 100)
    for name, d in CASES:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            print("%-12s 文件缺失" % name)
            continue
        inst = core.Instance(name, p)
        ri, ci = inst.ri, inst.ci
        av_o = inst.av_orig
        order = np.lexsort((ci, ri))
        ri_o, ci_o, av_o = ri[order], ci[order], av_o[order]
        rs = np.searchsorted(ri_o, np.arange(inst.m))
        re_ = np.searchsorted(ri_o, np.arange(inst.m), side="right")

        # 归一化系数（行序）
        ri_r, ci_r, av_r = inst.ri_r, inst.ci_r, inst.av_r
        rs2 = np.searchsorted(ri_r, np.arange(inst.m))
        re2 = np.searchsorted(ri_r, np.arange(inst.m), side="right")

        n_norm_int = n_orig_int = n_rows = 0
        vals_seen = set()
        for r in range(inst.m):
            s, e = rs[r], re_[r]
            if e <= s:
                continue
            n_rows += 1
            vo = av_o[s:e]
            vals_seen.update(np.round(vo, 9).tolist())
            if np.all(np.abs(vo - np.round(vo)) < 1e-9):
                n_orig_int += 1
            s2, e2 = rs2[r], re2[r]
            vn = av_r[s2:e2]
            if np.all(np.abs(vn - np.round(vn)) < 1e-9):
                n_norm_int += 1

        vs = sorted(vals_seen)
        vss = "{" + ",".join("%g" % v for v in vs[:6]) + ("..." if len(vs) > 6 else "") + "}"
        note = ""
        if n_orig_int == n_rows and n_norm_int < n_rows:
            note = "原始全整数，归一化破坏"
        elif n_orig_int == n_rows:
            note = "原始全整数，归一化也未破坏"
        else:
            note = "原始系数本身含小数"
        print("%-12s %-9d %-14s %-14s %-22s %s"
              % (name, n_rows,
                 "%d (%.0f%%)" % (n_norm_int, 100.0 * n_norm_int / max(1, n_rows)),
                 "%d (%.0f%%)" % (n_orig_int, 100.0 * n_orig_int / max(1, n_rows)),
                 vss, note))
    print("=" * 100)


if __name__ == "__main__":
    main()
