# -*- coding: utf-8 -*-
"""
超立方体下三角编码器（严格版 / 完整版）+ 高次项二次化
=======================================================
思路（用户提出的"超立方体下三角"路线）：

对每条约束 Σ a_j x_j (<= / >= / =) C：
  1) 符号归一化：负系数变量取补，统一成  Σ w_j v_j 形式，w_j > 0 整数，
     v_j = x_j (sign=+1) 或 1 - x_j (sign=-1)
  2) 精确违反指示（无误差）：
       <= 型  Σ w v <= C   ->  违反 ⟺ Σ w v >= C+1  ->  P = e_{C+1}(v)
       >= 型  Σ w v >= R   ->  违反 ⟺ Σ w v <= R-1  ->  P = e_{S-R+1}(u), u = 1-v
     其中 e_K 是**加权初等对称多项式**（严格下三角，不含中心格/对角线）：
       e_K(v) = Σ_{Σm_j=K, 0<=m_j<=w_j} [ Π_j C(w_j, m_j) ] · Π_j v_j
     性质：e_K(v) > 0  ⟺  Σ w_j v_j >= K ；Σ w_j v_j <= K-1 时恒为 0。
  3) 完整下三角版：先算 h_m（加权完全齐次对称多项式，含中心格/对角线）
       h_m(v) = Σ_{Σm_j=m} [ Π_j C(w_j+m_j-1, m_j) ] · Π_j v_j
     再用 Pascal 逆变换组合出 e_K：
       e_K = Σ_{j=1..K} (-1)^(K-j) · C(K-1, j-1) · h_j
  4) 二次化（Rosenberg gadget）：w = v_i·v_j 用一致性罚项
       P = v_i v_j - 2 v_i w - 2 v_j w + 3 w      (P = 0 当且仅当 w = v_i v_j)
     高次项 c·v_1...v_k  ->  c·w·v_3...v_k + λ·P，递归降到二次
  5) 代入 v_j -> x_j / (1-x_j) 展开，装配 QUBO（严格上三角）

**关键实现细节**：同一个变量在不同约束里的符号可能不同，因此项的 key 用
"(全局变量编号, 符号)" 二元组表示，而不是单纯的变量编号。
"""
from __future__ import annotations

import os
import sys
from functools import reduce
from itertools import combinations
from math import comb, gcd

import numpy as np
from scipy.sparse import coo_matrix

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
import miplib_sa_test as core  # noqa: E402


# ══════════════════════════════════════════════════════════════
# 1. 行规范化
# ══════════════════════════════════════════════════════════════

def canonical_rows(vals, lo, hi, tol=1e-9, use_gcd=True):
    """
    返回 [(w, signs, K)]，每条对应一个"违反指示 e_K(v)"。
    返回 None 表示该行无法处理（系数非整数 / 行本身不可行）。

    use_gcd=True: GCD 归一化。设 g = gcd(w_1..w_k)，则
      <= 型: Σw·v ≤ C ⟺ Σ(w/g)·v ≤ ⌊C/g⌋（左端是 g 的倍数，故精确等价）
      >= 型: Σw·v ≥ R ⟺ Σ(w/g)·v ≥ ⌈R/g⌉
    保持系数整数且不放大 K，只会让 K 变小 → e_K 项数 C(n,K) 大幅下降。
    """
    vals = np.asarray(vals, dtype=float)
    nz = np.abs(vals) > 1e-9
    if not nz.any():
        return []
    wa = np.abs(vals[nz])
    if np.max(np.abs(wa - np.round(wa))) > 1e-6:
        return None
    w = np.round(wa).astype(np.int64)
    if (w <= 0).any():
        return None
    sgn = np.where(vals[nz] > 0, 1, -1).astype(np.int8)
    S = int(w.sum())
    negsum = float(np.abs(vals[vals < -1e-9]).sum())
    lo_f, hi_f = np.isfinite(lo), np.isfinite(hi)

    g = 1
    if use_gcd:
        g = reduce(gcd, w.tolist())

    out = []
    if hi_f:
        C = int(round(hi + negsum))
        if C < 0:
            return None
        if g > 1:
            Cq, _rem = divmod(C, g)      # ⌊C/g⌋，余数丢弃仍精确等价
            w_out = w // g
        else:
            Cq, w_out = C, w
        out.append((w_out, sgn.copy(), Cq + 1))
    if lo_f:
        R = int(round(lo + negsum))
        K = S - R + 1
        if K <= 0:
            return None
        if g > 1:
            Rq = -((-R) // g)            # ⌈R/g⌉
            w_out = w // g
            K = S // g - Rq + 1          # S 亦是 g 的倍数，整除精确
            if K <= 0:
                return None
        else:
            w_out = w
        out.append((w_out, (-sgn).astype(np.int8), K))
    return out


# ══════════════════════════════════════════════════════════════
# 2. 严格下三角：加权初等对称多项式 e_K
# ══════════════════════════════════════════════════════════════

def build_e_K(w, K, cap_terms=2_000_000, max_nodes=None):
    terms = {}
    n = len(w)
    if K <= 0 or K > int(w.sum()):
        return terms
    st = {"n": 0, "ovf": False, "nodes": 0, "node_cap": max_nodes}

    def rec(j, rem, cur, coef):
        if st["ovf"]:
            return
        st["nodes"] += 1
        if st["node_cap"] and st["nodes"] > st["node_cap"]:
            st["ovf"] = True
            return
        if rem == 0:
            key = tuple(sorted(cur))
            terms[key] = terms.get(key, 0.0) + coef
            st["n"] += 1
            if st["n"] > cap_terms:
                st["ovf"] = True
            return
        if j >= n:
            return
        for m in range(0, min(int(w[j]), rem) + 1):
            c = comb(int(w[j]), m)
            if c == 0:
                continue
            if m:
                cur.append(j)
            rec(j + 1, rem - m, cur, coef * c)
            if m:
                cur.pop()
    rec(0, K, [], 1.0)
    return None if st["ovf"] else terms


# ══════════════════════════════════════════════════════════════
# 3. 完整下三角：加权完全齐次对称多项式 h_m + Pascal 逆变换
# ══════════════════════════════════════════════════════════════

def build_h_m(w, m, cap_terms=2_000_000, max_nodes=None):
    terms = {}
    n = len(w)
    if m <= 0:
        return terms
    st = {"n": 0, "ovf": False, "nodes": 0, "node_cap": max_nodes}

    def rec(j, rem, cur, coef):
        if st["ovf"]:
            return
        st["nodes"] += 1
        if st["node_cap"] and st["nodes"] > st["node_cap"]:
            st["ovf"] = True
            return
        if rem == 0:
            key = tuple(sorted(cur))
            terms[key] = terms.get(key, 0.0) + coef
            st["n"] += 1
            if st["n"] > cap_terms:
                st["ovf"] = True
            return
        if j >= n:
            return
        for mj in range(0, rem + 1):
            c = comb(int(w[j]) + mj - 1, mj)
            if c == 0:
                continue
            if mj:
                cur.append(j)
            rec(j + 1, rem - mj, cur, coef * c)
            if mj:
                cur.pop()
    rec(0, m, [], 1.0)
    return None if st["ovf"] else terms


def build_e_K_from_h(w, K, cap_terms=2_000_000, max_nodes=None):
    acc = {}
    for j in range(1, K + 1):
        hj = build_h_m(w, j, cap_terms, max_nodes)
        if hj is None:
            return None
        c = ((-1) ** (K - j)) * comb(K - 1, j - 1)
        for k, v in hj.items():
            acc[k] = acc.get(k, 0.0) + c * v
        if len(acc) > cap_terms:
            return None
    return {k: v for k, v in acc.items() if abs(v) > 1e-12}


# ══════════════════════════════════════════════════════════════
# 4. 二次化（Rosenberg gadget），节点 = (全局变量编号, 符号)
# ══════════════════════════════════════════════════════════════

def quadratize(terms, lam_quad, n_base):
    pending = {k: v for k, v in terms.items() if abs(v) > 1e-12}
    extra = {}
    n_aux = 0

    def bump(d, key, val):
        d[key] = d.get(key, 0.0) + val

    while True:
        high = [k for k in pending if len(k) > 2 and abs(pending[k]) > 1e-12]
        if not high:
            break
        key = max(high, key=lambda t: (len(t), t))
        c = pending.pop(key)
        n1, n2 = key[0], key[1]
        rest = key[2:]
        wnode = (n_base + n_aux, 1)
        n_aux += 1
        bump(pending, tuple(sorted((wnode,) + rest)), c)
        bump(extra, tuple(sorted((n1, n2))), lam_quad)
        bump(extra, tuple(sorted((n1, wnode))), -2.0 * lam_quad)
        bump(extra, tuple(sorted((n2, wnode))), -2.0 * lam_quad)
        bump(extra, (wnode,), 3.0 * lam_quad)
    for k, v in extra.items():
        bump(pending, k, v)
    return {k: v for k, v in pending.items() if abs(v) > 1e-12}, n_aux


# ══════════════════════════════════════════════════════════════
# 5. 装配：二次多项式 -> (h, Q, const)，含 v -> x 替换
# ══════════════════════════════════════════════════════════════

def assemble(quad_terms, n_orig, n_aux, obj_c, obj_const):
    n_total = n_orig + n_aux
    h = np.zeros(n_total, dtype=np.float64)
    h[:n_orig] = np.asarray(obj_c, dtype=np.float64)
    const = float(obj_const)
    qd = {}

    def add_expanded(nodes, coef):
        nonlocal const
        neg = [g for (g, s) in nodes if g < n_orig and s < 0]
        pos = [g for (g, s) in nodes if not (g < n_orig and s < 0)]
        for r in range(len(neg) + 1):
            for S in combinations(neg, r):
                c = coef * ((-1) ** r)
                idx = sorted(pos + list(S))
                if len(idx) == 0:
                    const += c
                elif len(idx) == 1:
                    h[idx[0]] += c
                elif len(idx) == 2:
                    i, j = idx
                    qd[(i, j)] = qd.get((i, j), 0.0) + c
                else:
                    raise RuntimeError("装配时出现次数 > 2 的项")

    for k, c in quad_terms.items():
        add_expanded(list(k), c)

    ri, ci, vv = [], [], []
    for (i, j), c in qd.items():
        if abs(c) < 1e-12:
            continue
        ri.append(i)
        ci.append(j)
        vv.append(c)
    if ri:
        Q = coo_matrix((vv, (ri, ci)), shape=(n_total, n_total)).tocsr()
        Q.sum_duplicates()
    else:
        Q = coo_matrix((n_total, n_total)).tocsr()
    return h, Q, const, n_total


# ══════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════

def build_simplex_qubo(inst, mode="strict", lam_scale=1.0, cap_terms=2_000_000,
                       K_full_cap=12, use_raw=True, use_gcd=True):
    """
    K_full_cap: 完整下三角模式下允许的最大 K。
    完整下三角要先把 h_1..h_K 全部展开，中间项数 ~ C(n_row+K-1, K)，
    当 K 较大时会爆炸，超过阈值直接跳过该行（并在 rows_skip 里计数）。

    use_raw=True: 用**归一化前的原始系数**（MIPLIB 原始数据几乎都是整数）。
    行归一化（除以行尺度）会把整数系数变成小数（如 -16 -> -0.94），
    而超立方体编码需要组合数 C(a_j, m_j)，要求 a_j 是正整数。
    """
    n_orig = inst.n
    cmax = max(1.0, float(inst.cmax))
    lam_con = lam_scale * 2.0 * cmax
    lam_quad = lam_scale * 4.0 * cmax

    if use_raw and hasattr(inst, "av_orig"):
        # 修复：av_orig 是 MPS 文件序、与排序后的 ri/ci 不对齐；
        # 用 av_r（行序、已归一化）乘回行尺度，得到与行序对齐的原始系数。
        ri_, ci_ = inst.ri_r, inst.ci_r
        av_ = inst.av_r * inst.scale[inst.ri_r]
        sc = inst.scale
        lb_, ub_ = inst.lb * sc, inst.ub * sc      # 还原原始右端
    else:
        ri_, ci_, av_ = inst.ri_r, inst.ci_r, inst.av_r
        lb_, ub_ = inst.lb, inst.ub
    rs = np.searchsorted(ri_, np.arange(inst.m))
    re_ = np.searchsorted(ri_, np.arange(inst.m), side="right")

    all_terms = {}
    rows_ok = rows_skip = 0
    Ks = []

    for r in range(inst.m):
        s, e = rs[r], re_[r]
        if e <= s:
            continue
        cols = ci_[s:e]
        vals = av_[s:e]
        cr = canonical_rows(vals, lb_[r], ub_[r], use_gcd=use_gcd)
        if cr is None:
            rows_skip += 1
            continue
        for (w, sgn, K) in cr:
            if mode == "full" and K > K_full_cap:
                rows_skip += 1
                continue
            t = build_e_K(w, K, cap_terms) if mode == "strict" \
                else build_e_K_from_h(w, K, cap_terms)
            if t is None:
                rows_skip += 1
                continue
            rows_ok += 1
            Ks.append(K)
            for key, coef in t.items():
                node = tuple(sorted((int(cols[j]), int(sgn[j])) for j in key))
                all_terms[node] = all_terms.get(node, 0.0) + lam_con * coef

    quad_terms, n_aux = quadratize(all_terms, lam_quad, n_orig) if all_terms \
        else ({}, 0)
    h, Q, const, n_total = assemble(quad_terms, n_orig, n_aux,
                                    inst.c, inst.obj_const)
    return dict(h=h, Q=Q, const=const, n_orig=n_orig, n_aux=n_aux,
                n_total=n_total, nnz=int(Q.nnz), rows_ok=rows_ok,
                rows_skip=rows_skip, mode=mode,
                stats=dict(lam_con=lam_con, lam_quad=lam_quad,
                           K_med=(float(np.median(Ks)) if Ks else 0.0),
                           K_max=(int(max(Ks)) if Ks else 0),
                           n_terms=len(all_terms)))


def main():
    import argparse
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\玻色\下三角算法\tests\miplib_qubo")
    ap.add_argument("--instances", required=True)
    ap.add_argument("--mode", default="strict", choices=["strict", "full"])
    ap.add_argument("--lam-scale", type=float, default=1.0)
    a = ap.parse_args()
    for name in [x.strip() for x in a.instances.split(",") if x.strip()]:
        inst = core.Instance(name, os.path.join(a.dir, name + ".mps"))
        q = build_simplex_qubo(inst, mode=a.mode, lam_scale=a.lam_scale)
        print("%-16s %-7s 原变量=%-6d 辅助=%-7d QUBO=%-7d 耦合=%-9d "
              "行ok/skip=%d/%d K中位=%.0f Kmax=%d 多项式项=%d"
              % (name, a.mode, q["n_orig"], q["n_aux"], q["n_total"], q["nnz"],
                 q["rows_ok"], q["rows_skip"], q["stats"]["K_med"],
                 q["stats"]["K_max"], q["stats"]["n_terms"]))


if __name__ == "__main__":
    main()
