# -*- coding: utf-8 -*-
"""
中心格与下三角口径验证
======================
用户的问题：超立方体取"下三角"时，是从**完全中心格**开始算（含中心格），
还是**不算中心格、往对角线下方移一格**（不含中心格）？

结论（本脚本穷举验证）：
  含中心格  i1>=i2>=...>=im  ->  完整下三角  ->  h_m = C(S+m-1, m)
  不含中心格 i1> i2>...>im   ->  严格下三角  ->  e_m = C(S,  m)
  只有"不含中心格"的严格下三角，取到 C+1 阶时才是 sum(x)<=C 的精确违反指示。
"""
from __future__ import annotations

import itertools
import sys
from math import comb

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def region(mode, n, m):
    """返回下三角区域的下标元组集合（0-indexed，按非增序规范化）"""
    if mode == "full":      # 含中心格 / 含整条对角线
        return sorted({tuple(sorted(idx, reverse=True))
                       for idx in itertools.combinations_with_replacement(range(n), m)})
    else:                   # 严格下三角 / 不含中心格
        return sorted({tuple(sorted(idx, reverse=True))
                       for idx in itertools.combinations(range(n), m)})


def poly_value(x, region_idx):
    return sum(1 for idx in region_idx if all(x[i] for i in idx))


def center_cell(n, m):
    """超立方体的完全中心格；仅 n 为奇数时存在（落在对角线上）"""
    if n % 2 == 0:
        return None
    c = (n - 1) // 2
    return (c,) * m


def main():
    print("=" * 80)
    print("[A] 中心格归属：含中心格 = 完整下三角；不含 = 严格下三角")
    print("    %-4s %-4s %-14s %-12s %-12s %s"
          % ("n", "m", "中心格(1-index)", "完整项数", "严格项数", "中心格在完整里?"))
    for n in (3, 4, 5):
        for m in (2, 3):
            cc = center_cell(n, m)
            full = region("full", n, m)
            strict = region("strict", n, m)
            in_full = (cc in full) if cc else "-"
            in_strict = (cc in strict) if cc else "-"
            ccs = ("(" + ",".join(str(i + 1) for i in cc) + ")") if cc else "不存在(n为偶)"
            print("    %-4d %-4d %-14s %-12d %-12d full=%s strict=%s"
                  % (n, m, ccs, len(full), len(strict), in_full, in_strict))
    print("    -> 中心格只在 n 为奇数时存在，且**只属于完整下三角**，严格下三角里没有它。")

    print("\n[B] 两种口径对应的多项式（穷举 n<=6, m<=4）")
    bad = 0
    for n in range(2, 7):
        for m in range(1, 5):
            full = region("full", n, m)
            strict = region("strict", n, m)
            for bits in itertools.product([0, 1], repeat=n):
                x = list(bits)
                S = sum(x)
                if poly_value(x, full) != comb(S + m - 1, m):
                    bad += 1
                if poly_value(x, strict) != comb(S, m):
                    bad += 1
    print("    完整 -> h_m = C(S+m-1,m) ; 严格 -> e_m = C(S,m)   不匹配数=%d %s"
          % (bad, "[PASS]" if bad == 0 else "[FAIL]"))

    print("\n[C] 谁能当 'sum(x) <= C' 的精确违反指示（S<=C 时恒 0）")
    print("    %-6s %-12s %-22s %-22s" % ("约束C", "口径", "S<=C 时取值", "S>=C+1 时取值"))
    for C in (0, 1, 2):
        for mode, name in (("strict", "严格(不含中心)"), ("full", "完整(含中心)")):
            z_ok, p_ok = True, True
            for n in range(C + 2, 7):
                idxs = region(mode, n, C + 1)
                for bits in itertools.product([0, 1], repeat=n):
                    x = list(bits)
                    S = sum(x)
                    v = poly_value(x, idxs)
                    if S <= C and v != 0:
                        z_ok = False
                    if S >= C + 1 and v <= 0:
                        p_ok = False
            print("    %-6d %-12s %-22s %-22s %s"
                  % (C, name,
                     "恒为 0" if z_ok else "非 0 (不可用)",
                     "严格 > 0" if p_ok else "存在 0",
                     "[PASS]" if (z_ok and p_ok) else "[不满足违反指示]"))

    print("\n[D] 中心格那一项降阶后是什么")
    print("    中心格项 = a_c^m * x_c^m，因 x^m = x  ->  a_c^m * x_c  =  线性项（不是常数）")
    print("    常数项的唯一来源是展开式中的 d^m 项（d = 约束常数部分）")

    print("\n[E] 项数对比（下三角区域元素个数）")
    print("    %-4s %-4s %-14s %-16s" % ("n", "m", "严格 C(n,m)", "完整 C(n+m-1,m)"))
    for (n, m) in [(2, 2), (3, 2), (3, 3), (4, 3), (5, 3), (5, 4)]:
        print("    %-4d %-4d %-14d %-16d" % (n, m, comb(n, m), comb(n + m - 1, m)))
    print("=" * 80)


if __name__ == "__main__":
    main()
