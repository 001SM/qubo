# -*- coding: utf-8 -*-
"""
小规模穷举验证：混合编码（strict e_K + 松弛兜底）精确性
========================================================
方法：
  1) 从真实 MIPLIB 实例抽取小规模子问题（变量数 <= 12）
  2) build_hybrid_qubo 构造混合 QUBO（strict 优先、跳过侧松弛兜底）
  3) 穷举 QUBO 全部变量（含松弛/辅助）求全局最优
  4) 判定：QUBO 最优解的 x 部分可行 且 目标值 == 原问题子问题最优
  5) 附加一致性检查：全部侧严格可编码时，hybrid 与 build_simplex_qubo
     的 (h, Q, const) 应完全一致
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
from hybrid_build import build_hybrid_qubo     # noqa: E402
from verify_simplex_small import extract_sub, brute_qubo  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CASES = [
    ("sorrell7", r"D:\玻色\下三角算法\tests\miplib_qubo", 10),
    ("f2000",    r"D:\玻色\下三角算法\tests\miplib_run2", 8),
    ("circ10-3", r"D:\玻色\下三角算法\tests\miplib_qubo", 10),
    ("d20200",   r"D:\玻色\下三角算法\tests\miplib_run2", 8),
]


def main():
    print("=" * 100)
    print("%-14s %-8s %-5s %-6s %-7s %-11s %-11s %-6s %s"
          % ("实例", "编码", "变量", "松弛", "辅助", "原问题最优", "QUBO解目标",
             "可行", "判定"))
    print("-" * 100)
    all_ok = True
    for name, d, mv in CASES:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            print("%-14s 文件缺失" % name)
            continue
        inst_full = core.Instance(name, p)
        for sd in (1, 2, 3):
            sub = extract_sub(inst_full, max_vars=mv, seed=sd)
            if sub is None:
                continue
            # 原问题穷举
            best_obj = None
            for bits in itertools.product([0, 1], repeat=sub.n):
                x = np.array(bits, dtype=np.float64)
                lhs = sub.lhs_init(x)
                if float(sub.viol(lhs).sum()) > sub.tol:
                    continue
                obj = float(sub.c @ x) + sub.obj_const
                if best_obj is None or obj < best_obj - 1e-9:
                    best_obj = obj
            if best_obj is None:
                print("%-14s seed=%d 子问题无可行解，跳过" % (name, sd))
                continue
            for slack in ("binary", "unary"):
                q = build_hybrid_qubo(sub, slack=slack)
                if q["n_total"] > 22:
                    continue
                bits, energy = brute_qubo(q["h"], q["Q"], q["const"],
                                          q["n_total"], 22)
                if bits is None:
                    continue
                x = np.array(bits[:sub.n], dtype=np.float64)
                lhs = sub.lhs_init(x)
                nbad = int((sub.viol(lhs) > sub.tol).sum())
                obj = float(sub.c @ x) + sub.obj_const
                ok = (nbad == 0) and abs(obj - best_obj) < 1e-6
                all_ok = all_ok and ok
                print("%-14s %-8s %-5d %-6d %-7d %-11.4g %-11.4g %-6s %s"
                      % (name + "#" + str(sd), slack, sub.n, q["n_slack"],
                         q["n_aux"], best_obj, obj,
                         "是" if nbad == 0 else "否(%d)" % nbad,
                         "[精确]" if ok else "[偏差]"))

    # 一致性检查：hybrid(无兜底触发时) == pure strict
    print("-" * 100)
    print("一致性检查（hybrid vs pure strict，全覆盖实例）")
    for name, d in (("sorrell7", r"D:\玻色\下三角算法\tests\miplib_qubo"),):
        inst = core.Instance(name, os.path.join(d, name + ".mps"))
        q1 = build_simplex_qubo(inst, mode="strict", use_gcd=True)
        q2 = build_hybrid_qubo(inst, mode="strict", fallback=True)
        dh = float(np.abs(q1["h"] - q2["h"][:q1["n_total"]]).max()) \
            if q2["n_total"] >= q1["n_total"] else float("inf")
        from scipy.sparse import issparse
        Q1 = q1["Q"]
        Q2 = q2["Q"][:q1["n_total"], :q1["n_total"]]
        dq = abs(Q1 - Q2).max() if Q1.nnz or Q2.nnz else 0.0
        same = (q1["n_total"] == q2["n_total"] and q2["rows_fb"] == 0
                and dh < 1e-9 and dq < 1e-9
                and abs(q1["const"] - q2["const"]) < 1e-9)
        print("%-14s hybrid 总变量=%d strict 总变量=%d 兜底侧=%d "
              "Δh=%.2g ΔQ=%.2g → %s"
              % (name, q2["n_total"], q1["n_total"], q2["rows_fb"], dh, dq,
                 "[一致]" if same else "[不一致]"))
        all_ok = all_ok and same
    print("=" * 100)
    print("总体判定: " + ("全部通过" if all_ok else "存在失败项"))


if __name__ == "__main__":
    main()
