# -*- coding: utf-8 -*-
"""
GCD 归一化效果验证
==================
对比 use_gcd=False（原版）vs use_gcd=True（GCD 归一化）。

原理：设 g = gcd(w_1..w_k)，
  Σw·v ≤ C ⟺ Σ(w/g)·v ≤ ⌊C/g⌋   （左端是 g 的倍数，精确等价）
  Σw·v ≥ R ⟺ Σ(w/g)·v ≥ ⌈R/g⌉
K 只减不增，e_K 项数随之下降。

统计方法：e_K 的单项式个数 = Π_j (1+z+...+z^{w_j}) 中 z^K 的系数，
用 DP 计数（不逐个枚举），超过 cap（与主流程 cap_terms 一致 = 200 万）
即视为"跳过"，与真实构建行为对应。
"""
from __future__ import annotations

import os
import sys
import time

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

CAP = 2_000_000   # 与主流程 cap_terms 一致


def count_monomials(w, K, cap=CAP):
    """e_K 单项式个数：Π(1+...+z^{w_j}) 的 z^K 系数；超 cap 返回 None。"""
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
            v = pref
            if v > cap:
                return None
            ndp[k] = v
        dp = ndp
    c = dp[K]
    return None if c > cap else c


def row_stats(inst, use_gcd):
    """逐行 canonical_rows + DP 计数，返回统计。"""
    order = np.lexsort((inst.ci, inst.ri))
    ri_, ci_, av_ = inst.ri[order], inst.ci[order], inst.av_orig[order]
    sc = inst.scale
    lb_, ub_ = inst.lb * sc, inst.ub * sc
    rs = np.searchsorted(ri_, np.arange(inst.m))
    re_ = np.searchsorted(ri_, np.arange(inst.m), side="right")

    n_rows = n_ok = n_skip = 0
    Ks = []
    terms_total = 0
    k_reduced = 0
    for r in range(inst.m):
        s, e = rs[r], re_[r]
        if e <= s:
            continue
        n_rows += 1
        cr = sb.canonical_rows(av_[s:e], lb_[r], ub_[r], use_gcd=use_gcd)
        if cr is None:
            n_skip += 1
            continue
        ok = True
        for (w, sgn, K) in cr:
            c = count_monomials(w, K)
            if c is None:
                ok = False
                continue
            terms_total += c
            Ks.append(K)
        if ok:
            n_ok += 1
        else:
            n_skip += 1
    return dict(rows=n_rows, ok=n_ok, skip=n_skip,
                K_med=float(np.median(Ks)) if Ks else 0.0,
                K_max=int(max(Ks)) if Ks else 0,
                K_sum=int(sum(Ks)), terms=terms_total,
                k_reduced=k_reduced)


def main():
    print("=" * 112)
    print("行级统计（strict 模式 e_K；单项式计数 DP，上限 200 万 = 主流程 cap_terms）")
    print("=" * 112)
    print("%-12s | %-36s | %-36s | %s"
          % ("实例", "原版 K中位/K最大/可编码/跳过", "GCD归一化 K中位/K最大/可编码/跳过", "K总和(旧→新) 项数(旧→新)"))
    print("-" * 112)
    for name, d in CASES:
        p = os.path.join(d, name + ".mps")
        t0 = time.time()
        inst = core.Instance(name, p)
        t1 = time.time()
        s_old = row_stats(inst, use_gcd=False)
        s_new = row_stats(inst, use_gcd=True)
        print("%-12s | K=%.0f/%-6d ok=%-6d skip=%-6d | K=%.0f/%-6d ok=%-6d skip=%-6d"
              " | %d→%d  %.3g→%.3g  (载%.0fs 统计%.0fs)"
              % (name, s_old["K_med"], s_old["K_max"], s_old["ok"], s_old["skip"],
                 s_new["K_med"], s_new["K_max"], s_new["ok"], s_new["skip"],
                 s_old["K_sum"], s_new["K_sum"],
                 s_old["terms"] if s_old["terms"] else 0,
                 s_new["terms"] if s_new["terms"] else 0,
                 t1 - t0, time.time() - t1), flush=True)

    print()
    print("=" * 112)
    print("完整 QUBO 构建（strict，use_raw=True）：验证端到端一致性")
    print("=" * 112)
    print("%-12s | %-40s | %-40s" % ("实例", "原版 辅助/QUBO变量/行ok-skip/Kmax", "GCD归一化 辅助/QUBO变量/行ok-skip/Kmax"))
    print("-" * 112)
    for name in ("sorrell7", "ramos3"):
        d = dict(CASES)[name]
        inst = core.Instance(name, os.path.join(d, name + ".mps"))
        r_old = sb.build_simplex_qubo(inst, mode="strict", use_gcd=False)
        r_new = sb.build_simplex_qubo(inst, mode="strict", use_gcd=True)
        print("%-12s | 辅助=%-6d QUBO=%-6d ok/skip=%d/%d Kmax=%-3d"
              " | 辅助=%-6d QUBO=%-6d ok/skip=%d/%d Kmax=%-3d"
              % (name,
                 r_old["n_aux"], r_old["n_total"], r_old["rows_ok"], r_old["rows_skip"],
                 r_old["stats"]["K_max"],
                 r_new["n_aux"], r_new["n_total"], r_new["rows_ok"], r_new["rows_skip"],
                 r_new["stats"]["K_max"]), flush=True)


if __name__ == "__main__":
    main()
