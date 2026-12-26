# -*- coding: utf-8 -*-
"""
小规模穷举验证：超立方体下三角编码（严格 / 完整）是否**精确无误差**
====================================================================
方法：
  1) 从真实 MIPLIB 实例抽取小规模子问题（变量数 <= 12）
  2) 分别用三种编码构造 QUBO：
       strict : 严格下三角 e_K（不含中心格/对角线）
       full   : 完整下三角 h 基组合出 e_K（含中心格/对角线）
       binary : 现有二元松弛 + 平方罚项（对照）
  3) **穷举 QUBO 全部变量**（含辅助变量）求全局最优
  4) 比较：QUBO 最优解的 x 部分是否可行、目标值是否等于原问题子问题最优
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import miplib_sa_test as core          # noqa: E402
from simplex_build import build_simplex_qubo   # noqa: E402
from qubo_build import build_qubo               # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ── 迷你实例（供子问题使用） ─────────────────────────────────
class MiniInst:
    def __init__(self, n, c, rows, lbs, ubs, obj_const=0.0):
        self.n = n
        self.m = len(rows)
        self.c = np.asarray(c, dtype=float)
        self.cmax = float(np.abs(self.c).max()) if self.c.size else 1.0
        self.obj_const = float(obj_const)
        self.lb = np.asarray(lbs, dtype=float)
        self.ub = np.asarray(ubs, dtype=float)
        ri, ci, av = [], [], []
        for r, (cols, vals) in enumerate(rows):
            for cc, vv in zip(cols, vals):
                ri.append(r)
                ci.append(cc)
                av.append(vv)
        if ri:
            order = np.lexsort((np.array(ci), np.array(ri)))
            self.ri_r = np.array(ri, dtype=np.int64)[order]
            self.ci_r = np.array(ci, dtype=np.int64)[order]
            self.av_r = np.array(av, dtype=float)[order]
        else:
            self.ri_r = np.zeros(0, dtype=np.int64)
            self.ci_r = np.zeros(0, dtype=np.int64)
            self.av_r = np.zeros(0, dtype=float)
        self.ri, self.ci, self.av = self.ri_r, self.ci_r, self.av_r
        self.tol = 1e-6

    def lhs_init(self, x):
        lhs = np.zeros(self.m)
        np.add.at(lhs, self.ri, self.av * np.asarray(x)[self.ci])
        return lhs

    def viol(self, lhs):
        v = np.maximum(0.0, lhs - self.ub) + np.maximum(0.0, self.lb - lhs)
        v[~np.isfinite(self.lb) & ~np.isfinite(self.ub)] = 0.0
        return v


def extract_sub(inst, max_vars=12, seed=0, prefer_rows=None):
    """抽取小规模子问题：选行 -> 取变量并集（限制规模）"""
    rng = np.random.RandomState(seed)
    ri, ci, av = inst.ri_r, inst.ci_r, inst.av_r
    rs = np.searchsorted(ri, np.arange(inst.m))
    re_ = np.searchsorted(ri, np.arange(inst.m), side="right")
    order = np.arange(inst.m)
    rng.shuffle(order)
    picked_rows, varset = [], set()
    for r in order:
        s, e = rs[r], re_[r]
        if e <= s:
            continue
        cols = [int(c) for c in ci[s:e]]
        if any(c >= len(inst.c) for c in cols):
            continue
        if len(varset | set(cols)) > max_vars:
            continue
        picked_rows.append(r)
        varset |= set(cols)
        if len(varset) >= max_vars and len(picked_rows) >= 6:
            break
    if not varset:
        return None
    vlist = sorted(varset)
    remap = {g: i for i, g in enumerate(vlist)}
    rows, lbs, ubs = [], [], []
    for r in picked_rows:
        s, e = rs[r], re_[r]
        cols = [remap[int(c)] for c in ci[s:e]]
        vals = [float(v) for v in av[s:e]]
        rows.append((cols, vals))
        lbs.append(inst.lb[r])
        ubs.append(inst.ub[r])
    c = [float(inst.c[g]) for g in vlist]
    return MiniInst(len(vlist), c, rows, lbs, ubs, inst.obj_const)


def brute_qubo(h, Q, const, n_total, limit=20):
    """穷举 QUBO 全部变量（n_total <= limit）"""
    if n_total > limit:
        return None, None
    Qd = np.asarray(Q.todense(), dtype=np.float64) if hasattr(Q, "todense") \
        else np.asarray(Q, dtype=np.float64)
    best_e, best_bits = None, None
    for bits in itertools.product([0, 1], repeat=n_total):
        b = np.array(bits, dtype=np.float64)
        e = float(b @ (Qd @ b)) + float(h @ b) + const
        if best_e is None or e < best_e - 1e-9:
            best_e, best_bits = e, bits
    return best_bits, best_e


def brute_original(inst, max_vars=16):
    """穷举原问题子问题（满足约束下最小化目标）"""
    best_obj, best_x = None, None
    for bits in itertools.product([0, 1], repeat=inst.n):
        x = np.array(bits, dtype=np.float64)
        lhs = inst.lhs_init(x)
        if float(inst.viol(lhs).sum()) > inst.tol:
            continue
        obj = float(inst.c @ x) + inst.obj_const
        if best_obj is None or obj < best_obj - 1e-9:
            best_obj, best_x = obj, bits
    return best_x, best_obj


def check(name, inst, mode, max_total=20):
    q = build_simplex_qubo(inst, mode=mode)
    n_total = q["n_total"]
    if n_total > max_total:
        return dict(name=name, mode=mode, skipped=f"规模 {n_total} > {max_total}")
    bits, energy = brute_qubo(q["h"], q["Q"], q["const"], n_total, max_total)
    x = np.array(bits[:inst.n], dtype=np.float64)
    lhs = inst.lhs_init(x)
    nbad = int((inst.viol(lhs) > inst.tol).sum())
    obj = float(inst.c @ x) + inst.obj_const
    return dict(name=name, mode=mode, n_total=n_total, n_aux=q["n_aux"],
                x=bits[:inst.n], feasible=(nbad == 0), nbad=nbad, obj=obj,
                energy=energy, rows_ok=q["rows_ok"], rows_skip=q["rows_skip"])


def main():
    cases = [
        ("sorrell7", r"D:\玻色\下三角算法\tests\miplib_qubo", 10),
        ("f2000", r"D:\玻色\下三角算法\tests\miplib_run2", 8),
        ("circ10-3", r"D:\玻色\下三角算法\tests\miplib_qubo", 10),
    ]
    seeds = [1, 2, 3]
    print("=" * 96)
    print("%-12s %-8s %-6s %-7s %-9s %-10s %-12s %s"
          % ("实例", "编码", "变量", "辅助", "原问题最优", "QUBO解目标", "可行", "判定"))
    print("-" * 96)
    for name, d, mv in cases:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            print("%-12s 文件缺失" % name)
            continue
        inst_full = core.Instance(name, p)
        for sd in seeds:
            sub = extract_sub(inst_full, max_vars=mv, seed=sd)
            if sub is None:
                continue
            bx, bobj = brute_original(sub)
            if bobj is None:
                print("%-12s seed=%d 子问题无可行解，跳过" % (name, sd))
                continue
            for mode in ("strict", "full", "binary"):
                if mode == "binary":
                    q = build_qubo(sub, slack="binary")
                    n_total = q["n_total"]
                    if n_total > 20:
                        continue
                    bits, energy = brute_qubo(q["h"], q["Q"], q["const"],
                                              n_total, 20)
                    n_aux = q["n_slack"]
                else:
                    r = check(name, sub, mode)
                    if "skipped" in r:
                        continue
                    bits = r["x"]
                    energy = r["energy"]
                    n_total = r["n_total"]
                    n_aux = r["n_aux"]
                x = np.array(bits[:sub.n], dtype=np.float64)
                lhs = sub.lhs_init(x)
                nbad = int((sub.viol(lhs) > sub.tol).sum())
                obj = float(sub.c @ x) + sub.obj_const
                ok = (nbad == 0) and abs(obj - bobj) < 1e-6
                print("%-12s %-8s %-6d %-7d %-9.4g %-10.4g %-12s %s"
                      % (name + "#" + str(sd), mode, sub.n, n_aux, bobj, obj,
                         "是" if nbad == 0 else "否(%d)" % nbad,
                         "[精确]" if ok else "[偏差]"))
    print("=" * 96)


if __name__ == "__main__":
    main()
