# -*- coding: utf-8 -*-
"""
违反指示的三条硬性质验证
========================
1) 零区间恒为 0：S = Σw·v ≤ C 时 e_{C+1}(v) 恒等于 0（穷举）
2) 最小正跳变 gap = min{ e_K(v) > 0 }，统计各情形下的最小非零值
3) 无抵消性：strict 版 e_K 的所有单项式系数 >= 0（结构上非负，不是大数相消）
4) 二次化 Rosenber gadget 的值域 {0,1}（一致性间隙 = 1，λ_quad 足够大即精确）
"""
from __future__ import annotations

import sys
from itertools import product

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
import simplex_build as sb  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def eval_terms(terms, sel):
    """terms: {key: coef}, key = 变量下标元组（可含重复）；sel: 0/1 赋值列表"""
    tot = 0.0
    for key, c in terms.items():
        if all(sel[j] for j in key):
            tot += c
    return tot


def check_case(w, C, verbose=False):
    import numpy as np
    w = np.asarray(w, dtype=np.int64)
    K = C + 1
    terms = sb.build_e_K(w, K)
    n = len(w)
    zero_ok = True
    min_pos = None
    max_feas = None
    worst = None
    for bits in product((0, 1), repeat=n):
        S = sum(wi * b for wi, b in zip(w, bits))
        val = eval_terms(terms, list(bits))
        if S <= C:
            if abs(val) > 1e-12:
                zero_ok = False
                if verbose:
                    print("   零区间违例:", bits, "S=", S, "e=", val)
            max_feas = max(max_feas or 0, val)
        else:
            if val <= 0:
                zero_ok = False
                if verbose:
                    print("   违约区间非正:", bits, "S=", S, "e=", val)
            if min_pos is None or val < min_pos:
                min_pos, worst = val, bits
    # 系数非负性
    coef_nonneg = all(c >= 0 for c in terms.values())
    return dict(K=K, n=n, S_max=sum(w), zero_ok=zero_ok, min_pos=min_pos,
                max_feas=max_feas, coef_nonneg=coef_nonneg,
                n_terms=len(terms), worst=worst)


def main():
    print("=" * 96)
    print("性质 1 & 2 & 3：零区间恒为 0 / 最小正跳变 / 系数非负（穷举所有 0-1 赋值）")
    print("=" * 96)
    print("%-26s %-4s %-8s %-12s %-12s %-10s %s"
          % ("行 (w, C)", "K", "项数", "可行区最大|e|", "最小正跳变", "系数非负", "判定"))
    print("-" * 96)
    cases = [
        ([1, 1, 1, 1], 0), ([1, 1, 1, 1], 1), ([1, 1, 1, 1], 2),
        ([1, 1, 1, 1, 1], 2), ([1, 1, 1, 1, 1], 3),
        ([2, 3, 5, 7], 4), ([2, 3, 5, 7], 9), ([3, 2], 3),
        ([4, 4, 6, 9], 7), ([6, 10, 15], 12), ([1, 2, 4, 8, 16], 10),
    ]
    all_ok = True
    for w, C in cases:
        r = check_case(w, C)
        ok = r["zero_ok"] and r["coef_nonneg"] and r["max_feas"] == 0
        all_ok = all_ok and ok
        print("%-26s %-4d %-8d %-12g %-12g %-10s %s"
              % (f"w={w} C={C}", r["K"], r["n_terms"], r["max_feas"],
                 r["min_pos"], "是" if r["coef_nonneg"] else "否",
                 "PASS" if ok else "FAIL"))
    print("-" * 96)
    print("总体：", "全部 PASS" if all_ok else "存在 FAIL")
    print("注：最小正跳变不一定等于 1（加权时应为 min ΠC(w_j,m_j)），但恒 > 0 且可达，"
          "故 λ > 目标跨度即可保证严格。")

    print()
    print("=" * 96)
    print("性质 4：二次化一致性罚项 P = v_i v_j - 2 v_i w - 2 v_j w + 3 w 的值域")
    print("=" * 96)
    vals = {}
    for vi, vj, wq in product((0, 1), repeat=3):
        P = vi * vj - 2 * vi * wq - 2 * vj * wq + 3 * wq
        vals[(vi, vj, wq)] = P
    bad = {k: v for k, v in vals.items() if v not in (0, 1)}
    consistent = {k: v for k, v in vals.items() if v == 0}
    print("取值集合:", sorted(set(vals.values())))
    print("为 0 的 (v_i, v_j, w) 组合数:", len(consistent), "（应=4：w=v_i*v_j 的 4 种一致情形）")
    print("|值| >= 2 的组合:", bad if bad else "无")
    print("→ 一致性间隙 = 1，λ_quad > 目标跨度即可精确；否则是唯一的误差入口")


if __name__ == "__main__":
    main()
