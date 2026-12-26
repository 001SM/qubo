# -*- coding: utf-8 -*-
"""
跳过行归因分析：跳过到底卡在"项数爆炸"还是"二次化辅助变量"？
================================================================
对每个实例逐行：
  - 计算 canonical_rows 给出的 K（严格版 e_K 的阶数）
  - 用 DP 计算单项式个数（上限 2e9，超限早退）
  - 分桶统计：<=2e6（当前可编码）/ 2e6-1e8 / 1e8-2e9 / 超限
同时报告"若不做二次化（HUBO 直接输出）：辅助变量=0 的行占比"
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
import miplib_sa_test as core  # noqa: E402
sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
import simplex_build as sb  # noqa: E402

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

BIG = 2 * 10 ** 9


def count_monomials(w, K, cap=BIG):
    K = int(K)
    if K <= 0:
        return 0
    dp = [0] * (K + 1)
    dp[0] = 1
    for wj in w.tolist():
        wj = int(wj)
        ndp = [0] * (K + 1)
        pref = 0
        for k in range(K + 1):
            pref += dp[k]
            lo = k - wj - 1
            if lo >= 0:
                pref -= dp[lo]
            if pref > cap:
                return None
            ndp[k] = pref
        dp = ndp
    c = dp[K]
    return None if c > cap else c


def main():
    print("=" * 118)
    print("跳过归因：项数分桶（严格版 e_K）。'当前可编码' = 项数 <= 200 万（主流程 cap_terms）")
    print("=" * 118)
    print("%-11s %-7s | %-16s %-16s %-16s %-16s | %s"
          % ("实例", "有效行", "<=200万(可编码)", "200万-1亿", "1亿-20亿", ">20亿(真爆炸)", "跳过的行 K 中位/最大"))
    print("-" * 118)
    tot_b = [0, 0, 0, 0]
    for name, d in CASES:
        inst = core.Instance(name, os.path.join(d, name + ".mps"))
        order = np.lexsort((inst.ci, inst.ri))
        ri_, ci_, av_ = inst.ri[order], inst.ci[order], inst.av_orig[order]
        sc = inst.scale
        lb_, ub_ = inst.lb * sc, inst.ub * sc
        rs = np.searchsorted(ri_, np.arange(inst.m))
        re_ = np.searchsorted(ri_, np.arange(inst.m), side="right")

        b = [0, 0, 0, 0]
        Ks_skip = []
        n_rows = 0
        for r in range(inst.m):
            s, e = rs[r], re_[r]
            if e <= s:
                continue
            n_rows += 1
            cr = sb.canonical_rows(av_[s:e], lb_[r], ub_[r], use_gcd=True)
            if cr is None:
                b[3] += 1
                continue
            worst = 0      # 该行最难的那个方向
            Ks = []
            for (w, sgn, K) in cr:
                c = count_monomials(w, K)
                if c is None:
                    worst = BIG + 1
                else:
                    worst = max(worst, c)
                Ks.append(K)
            if worst <= 2_000_000:
                b[0] += 1
            elif worst <= 10 ** 8:
                b[1] += 1
                Ks_skip.extend(Ks)
            elif worst <= BIG:
                b[2] += 1
                Ks_skip.extend(Ks)
            else:
                b[3] += 1
                Ks_skip.extend(Ks)
        for i in range(4):
            tot_b[i] += b[i]
        kmed = float(np.median(Ks_skip)) if Ks_skip else 0
        kmax = max(Ks_skip) if Ks_skip else 0
        print("%-11s %-7d | %-16d %-16d %-16d %-16d | %.0f / %d"
              % (name, n_rows, b[0], b[1], b[2], b[3], kmed, kmax), flush=True)

    print("-" * 118)
    tot = sum(tot_b)
    print("合计 %d 行：可编码 %d (%.1f%%) | 200万-1亿 %d | 1亿-20亿 %d | 真爆炸 %d"
          % (tot, tot_b[0], 100.0 * tot_b[0] / tot, tot_b[1], tot_b[2], tot_b[3]))
    print()
    print("解读：")
    print("  - '200万-1亿' 桶：放宽 cap 就能救回来的行（HUBO 不需要辅助变量，可放宽阈值）")
    print("  - '>20亿' 桶：真爆炸，任何表示都装不下，只能靠二元松弛兜底")
    print("  - '=200万以上' 与二次化无关：卡点是单项式个数，不是辅助变量数")


if __name__ == "__main__":
    main()
