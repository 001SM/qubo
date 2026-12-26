# -*- coding: utf-8 -*-
"""
超立方体"下三角"的数学性质验证（小规模穷举，只读验证）
=======================================================
验证 5 件事：
  1. 严格下三角（i1<i2<...<ik）之和 = 初等对称多项式 e_k = C(S,k)
  2. 完整下三角（i1<=i2<=...<=im，含重复下标）之和 = 完全齐次对称多项式 h_m = C(S+m-1,m)
  3. 两者关系：e_k = sum_j (-1)^(k-j) C(k-1,j-1) h_j
     （即"取完整下三角"再线性组合，可得到"严格下三角"）
  4. e_{C+1} 是"sum(x) <= C"的**精确违反指示**（S<=C 恒 0，S>=C+1 严格正）
  5. h_m 不是违反指示（S=1 就已非零）
并打印下三角区域的元素个数（严格 / 完整）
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


def e_k(x, k):
    """严格下三角：i1 < i2 < ... < ik，项数 C(n,k)"""
    n = len(x)
    if k > n:
        return 0
    return sum(1 for idx in itertools.combinations(range(n), k)
               if all(x[i] for i in idx))


def h_m(x, m):
    """完整下三角（非降序单形，含重复下标），项数 C(n+m-1,m)"""
    n = len(x)
    return sum(1 for idx in itertools.combinations_with_replacement(range(n), m)
               if all(x[i] for i in idx))


def main():
    NMAX, MMAX = 6, 4
    print("=" * 78)
    print("[1/2] 恒等式验证：e_k = C(S,k)，h_m = C(S+m-1,m)")
    bad = 0
    for n in range(2, NMAX + 1):
        for m in range(1, MMAX + 1):
            for bits in itertools.product([0, 1], repeat=n):
                x = list(bits)
                S = sum(x)
                if e_k(x, m) != comb(S, m):
                    bad += 1
                if h_m(x, m) != comb(S + m - 1, m):
                    bad += 1
    print("    穷举 n<=%d, m<=%d 全部组合 -> 不匹配数 = %d  %s"
          % (NMAX, MMAX, bad, "[PASS]" if bad == 0 else "[FAIL]"))

    print("\n[2/2] 转换关系：e_k = sum_j (-1)^(k-j) * C(k-1,j-1) * h_j")
    bad2 = 0
    for n in range(2, NMAX + 1):
        for k in range(1, MMAX + 1):
            for bits in itertools.product([0, 1], repeat=n):
                x = list(bits)
                lhs = e_k(x, k)
                rhs = sum(((-1) ** (k - j)) * comb(k - 1, j - 1) * h_m(x, j)
                          for j in range(1, k + 1))
                if lhs != rhs:
                    bad2 += 1
    print("    不匹配数 = %d  %s" % (bad2, "[PASS]" if bad2 == 0 else "[FAIL]"))

    print("\n[3] 违反指示验证：sum(x) <= C 用 e_{C+1} 是否精确")
    print("    %-6s %-8s %-10s %-10s %s" % ("C", "e阶数", "S<=C时", "S>=C+1时", "判定"))
    for C in range(0, 3):
        ok = True
        for n in range(C + 2, NMAX + 1):
            for bits in itertools.product([0, 1], repeat=n):
                x = list(bits)
                S = sum(x)
                v = e_k(x, C + 1)
                if S <= C and v != 0:
                    ok = False
                if S >= C + 1 and v <= 0:
                    ok = False
        print("    %-6d %-8d %-10s %-10s %s"
              % (C, C + 1, "恒为 0", "严格 > 0", "[PASS]" if ok else "[FAIL]"))

    print("\n[4] 完整下三角 h_m 能否直接作违反指示")
    for m in (2, 3):
        vals = [h_m([1] + [0] * 4, m)]
        print("    h_%d 在 S=1 时取值 = %d  -> %s"
              % (m, vals[0], "非零，不能直接作违反指示" if vals[0] else "为零"))

    print("\n[5] 下三角区域元素个数（n=变量数, m=阶数）")
    print("    %-8s %-8s %-16s %-16s" % ("n", "m", "严格 C(n,m)", "完整 C(n+m-1,m)"))
    for (n, m) in [(2, 2), (3, 3), (4, 3), (3, 2), (4, 2), (5, 3)]:
        print("    %-8d %-8d %-16d %-16d" % (n, m, comb(n, m), comb(n + m - 1, m)))

    print("\n[6] 完全对角项降阶（a_i^m * x_i^m = a_i^m * x_i，是线性项不是常数）")
    for a in (2.0, 3.0):
        for x in (0, 1):
            for m in (2, 3, 4):
                assert abs(a ** m * x ** m - a ** m * x) < 1e-12
    print("    x^m = x (x in {0,1}) 验证通过 -> 对角项 a_i^m 落到线性项，常数只来自展开的 d^m 项 [PASS]")

    print("=" * 78)


if __name__ == "__main__":
    main()
