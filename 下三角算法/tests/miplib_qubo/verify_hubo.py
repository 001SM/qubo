# -*- coding: utf-8 -*-
"""
HUBO 罚项可靠性验证（穷举逐点检验）
=================================================
对每个小规模子问题（真实 MIPLIB 实例抽取）：
  1) build_hybrid_hubo 构造 HUBO（strict e_K 高阶项，不二次化）
  2) 穷举全部 2^n 赋值，逐块计算 E(x) 与原问题 obj(x)、可行性
  3) 检验罚项的两条理论性质：
       (P1) x 可行   ⟹ E(x) - obj(x) == 0        （可行域罚恒为零）
       (P2) x 不可行 ⟹ E(x) - obj(x) > 0          （违反域罚严格为正）
  4) 全局最优：HUBO 最优解 x* 可行，且 obj(x*) == 原问题穷举最优
     （这一条同时验证罚权 λ 足够大 —— 没有任何不可行点能量更低）
  5) 附：HUBO 变量数 vs 二次化 QUBO 变量数（结构对比）
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import miplib_sa_test as core                     # noqa: E402
from hubo_build import build_hybrid_hubo          # noqa: E402
from hybrid_build import build_hybrid_qubo        # noqa: E402
from hubo_solver import brute_hubo                # noqa: E402
from verify_simplex_small import (extract_sub,   # noqa: E402
                                  brute_original)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CASES = [
    ("sorrell7",       r"D:\玻色\下三角算法\tests\miplib_qubo", 10),
    ("f2000",          r"D:\玻色\下三角算法\tests\miplib_run2", 8),
    ("circ10-3",       r"D:\玻色\下三角算法\tests\miplib_qubo", 10),
    ("d20200",         r"D:\玻色\下三角算法\tests\miplib_run2", 10),
    ("ex1010-pi",      r"D:\玻色\下三角算法\tests\miplib_run2", 10),
]
SEEDS = (1, 2, 3)
# 两套构造参数：默认（strict 优先）与强制兜底（cap 压到极小 → 大部分侧走松弛）
CONFIGS = [
    ("default", dict()),
    ("forcefb", dict(terms_side_cap=2, K_strict_cap=2)),
]


def row_views(sub):
    """子问题行视图（numpy 向量化可行性计算用）"""
    rs = np.searchsorted(sub.ri, np.arange(sub.m))
    re_ = np.searchsorted(sub.ri, np.arange(sub.m), side="right")
    out = []
    for r in range(sub.m):
        s, e = rs[r], re_[r]
        if e <= s:
            out.append((None, None, None))
        else:
            out.append((sub.ci[s:e], sub.av[s:e], (sub.lb[r], sub.ub[r])))
    return out


def x_matrix(n):
    """全部 2^n 个 x 赋值的 uint8 矩阵"""
    idx = np.arange(1 << n, dtype=np.uint64)
    X = np.empty((1 << n, n), dtype=np.uint8)
    for i in range(n):
        X[:, i] = ((idx >> i) & 1).astype(np.uint8)
    return X


def feas_obj_all(sub, views):
    """全部 2^n 个 x 的（可行掩码, 目标值）"""
    X = x_matrix(sub.n)
    obj = X @ np.asarray(sub.c, dtype=np.float64) + sub.obj_const
    feas = np.ones(X.shape[0], dtype=bool)
    for cols, vals, (lb, ub) in views:
        if cols is None:
            continue
        lhs = X[:, cols] @ vals
        bad = (lhs < lb - sub.tol) | (lhs > ub + sub.tol)
        feas &= ~bad
    return feas, obj


def run_case(name, sd, cfg_name, sub, hb, views, c, bobj):
    """
    单个（子问题 × 构造参数）的穷举验证，返回是否通过。
    正确语义（含松弛变量）：
      对每个原变量赋值 x，取 min over 松弛/辅助赋值 得 E_min(x)：
        (P1) x 可行   ⟹ E_min(x) - obj(x) == 0
        (P2) x 不可行 ⟹ E_min(x) - obj(x) > 0
      全局：min_x E_min(x) == bobj 且 argmin 的 x 可行。
    """
    n = sub.n
    ntot = hb["n_total"]
    minE = np.full(1 << n, np.inf)
    best = [np.inf, -1]          # (best_E, best_x_id)

    def per_block(X, E):
        xid = (X[:, :n] @ (1 << np.arange(n))).astype(np.int64)
        np.minimum.at(minE, xid, E)
        j = int(np.argmin(E))
        if E[j] < best[0] - 1e-12:
            best[0] = float(E[j])
            best[1] = int(xid[j])

    t0 = time.time()
    bits, _bestE, _ = brute_hubo(hb["terms"], hb["const"], ntot,
                                 limit=20, per_block=per_block)
    t_br = time.time() - t0
    feas, obj = feas_obj_all(sub, views)
    pen = minE - obj
    p1_max = float(np.abs(pen[feas]).max()) if feas.any() else 0.0
    p2_min = float(pen[~feas].min()) if (~feas).any() else np.inf
    nbad = 0 if feas[best[1]] else 1
    ok = (feas[best[1]]) and abs(obj[best[1]] - bobj) < 1e-6 \
        and p1_max < 1e-6 * max(1, abs(bobj)) and p2_min > 0 \
        and abs(best[0] - bobj) < 1e-6
    st = hb["stats"]
    print("%-16s#%-2d %-7s %-4d %-4d %-5s %-4d %-8d %-10.6g %-10.6g %-11.2g "
          "%-9.4g %s  [穷举%.2fs]"
          % (name.split("-")[0], sd, cfg_name, sub.n, hb["n_slack"],
             "%d/%d" % (hb["rows_ok"], hb["rows_fb"]),
             st["deg_max"], st["n_terms"], bobj, best[0],
             p1_max, p2_min,
             "[通过]" if ok else "[失败]", t_br))
    if not ok:
        print("    !! x*可行=%s obj(x*)=%.6g bobj=%.6g E*=%.6g p1=%.3g p2=%.3g"
              % (feas[best[1]], obj[best[1]], bobj, best[0], p1_max, p2_min))
    return ok


def main():
    print("=" * 118)
    print("HUBO 罚项穷举验证（不二次化；P1 可行罚=0 / P2 不可行罚>0 / 最优一致性）")
    print("=" * 118)
    hdr = ("%-20s %-6s %-4s %-4s %-4s %-8s %-10s %-10s %-11s %-9s %s"
           % ("子问题", "变量", "松弛", "侧s/f", "最高阶", "项数",
              "原最优", "HUBO最优", "P1最大误差", "P2最小罚", "判定"))
    print(hdr)
    print("-" * 118)
    n_pass = n_tot = 0
    agg = []
    for name, d, mv in CASES:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            print("%-20s 文件缺失：%s" % (name, p))
            continue
        inst_full = core.Instance(name, p)
        for sd in SEEDS:
            sub = extract_sub(inst_full, max_vars=mv, seed=sd)
            if sub is None:
                continue
            bx, bobj = brute_original(sub)
            if bobj is None:
                continue
            views = row_views(sub)
            c = np.asarray(sub.c, dtype=np.float64)
            for cfg_name, cfg_kw in CONFIGS:
                hb = build_hybrid_hubo(sub, **cfg_kw)
                if hb["n_total"] > 20:
                    continue
                n_tot += 1
                n_pass += run_case(name, sd, cfg_name, sub, hb, views, c,
                                   bobj)

    # HUBO vs QUBO 规模对比
    print("-" * 118)
    print("结构对比（同一子问题，HUBO 不二次化 vs QUBO 二次化）")
    print("%-20s %-10s %-10s %-10s %-10s"
          % ("子问题", "HUBO变量", "QUBO变量", "HUBO项", "QUBO耦合"))
    for name, d, mv in CASES[:4]:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            continue
        inst_full = core.Instance(name, p)
        for sd in SEEDS[:1]:
            sub = extract_sub(inst_full, max_vars=mv, seed=sd)
            if sub is None:
                continue
            hb = build_hybrid_hubo(sub)
            q = build_hybrid_qubo(sub)
            print("%-20s %-10d %-10d %-10d %-10d"
                  % (name.split("-")[0] + "#%d" % sd, hb["n_total"],
                     q["n_total"], hb["stats"]["n_terms"], q["nnz"]))
    print("=" * 118)
    print("总体判定：%d/%d 通过" % (n_pass, n_tot))


if __name__ == "__main__":
    main()
