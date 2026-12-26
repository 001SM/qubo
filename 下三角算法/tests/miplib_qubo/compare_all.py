# -*- coding: utf-8 -*-
"""
四种编码的规模 / 时间对比（超立方体严格下三角 vs 完整下三角 vs 二元松弛 vs 一元松弛）
=====================================================================================
用法：
  python compare_all.py            # 规模对比（快）
  python compare_all.py solve 120  # 追加求解对比（每个编码 120s SA）
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import miplib_sa_test as core                      # noqa: E402
from simplex_build import build_simplex_qubo       # noqa: E402
from qubo_build import build_qubo                  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 注意：完整集合如下（如需全跑，取消注释并替换 CASES）
#   ("sorrell7",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
#   ("ramos3",     r"D:\玻色\下三角算法\tests\miplib_qubo"),
#   ("circ10-3",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
#   ("f2000",      r"D:\玻色\下三角算法\tests\miplib_run2"),
#   ("d20200",     r"D:\玻色\下三角算法\tests\miplib_run2"),
CASES = [
    ("f2000",      r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("d20200",     r"D:\玻色\下三角算法\tests\miplib_run2"),
]


def build_one(inst, tag):
    """返回 (h, Q, const, n_orig, n_aux, n_total, nnz, rows_ok, rows_skip, sec)"""
    t0 = time.time()
    if tag in ("strict", "full"):
        # 完整下三角中间项数会爆炸：用更小的上限 + K 阈值保护
        q = build_simplex_qubo(
            inst, mode=tag,
            cap_terms=(200_000 if tag == "full" else 2_000_000),
            K_full_cap=10)
        return (q["h"], q["Q"], q["const"], q["n_orig"], q["n_aux"],
                q["n_total"], q["nnz"], q["rows_ok"], q["rows_skip"],
                time.time() - t0)
    slack = "binary" if tag == "binary" else "unary"
    q = build_qubo(inst, slack=slack)
    return (q["h"], q["Q"], q["const"], q["n_orig"], q["n_slack"],
            q["n_total"], q["nnz"], q["n_cons"], 0, time.time() - t0)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "scale"
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0

    out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "compare_all.md"), "a", encoding="utf-8")
    lines = []

    def emit(s):
        print(s, flush=True)
        lines.append(s)
        out.write(s + "\n")
        out.flush()

    emit("\n" + "=" * 112)
    emit("对比开始 %s   stage=%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), stage))
    emit("%-12s %-8s %-7s %-9s %-8s %-9s %-9s %-10s %-10s %s"
         % ("实例", "编码", "原变量", "辅助变量", "总变量", "耦合数", "行ok", "行skip",
            "编码秒", "备注"))
    emit("-" * 112)

    results = []
    for name, d in CASES:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            emit("%-12s 文件缺失: %s" % (name, p))
            continue
        inst = core.Instance(name, p)
        for tag in ("strict", "full", "binary", "unary"):
            try:
                (h, Q, const, n_orig, n_aux, n_total, nnz,
                 rok, rsk, sec) = build_one(inst, tag)
            except MemoryError:
                emit("%-12s %-8s %-7d %-9s %-8s %-9s %-9s %-10s %-10s 内存不足"
                     % (name, tag, inst.n, "-", "-", "-", "-", "-", "-"))
                continue
            except Exception as ex:
                emit("%-12s %-8s %-7d %-9s %-8s %-9s %-9s %-10s %-10s 失败: %s"
                     % (name, tag, inst.n, "-", "-", "-", "-", "-", "-",
                        str(ex)[:40]))
                continue
            note = ""
            if tag in ("strict", "full") and rsk:
                note = "跳过 %d 行" % rsk
            emit("%-12s %-8s %-7d %-9d %-8d %-9d %-9d %-10d %-10.2f %s"
                 % (name, tag, n_orig, n_aux, n_total, nnz, rok, rsk, sec, note))
            results.append(dict(name=name, tag=tag, inst=inst, h=h, Q=Q,
                                const=const, n_orig=n_orig, n_total=n_total,
                                n_aux=n_aux, nnz=nnz, sec=sec))

    if stage == "solve":
        emit("")
        emit("求解对比（SA 预算 %.0fs/编码，迭代消元）" % budget)
        emit("%-12s %-8s %-12s %-10s %-12s %s"
             % ("实例", "编码", "目标值", "可行", "违反行数", "耗时s"))
        emit("-" * 112)
        from run_qubo_sa import solve_qubo
        for r in results:
            try:
                bits, energy, cterm, rnd, wall = solve_qubo(
                    r["h"], r["Q"], budget_s=budget, seed=42, max_rounds=6,
                    steps_cap=150000, boost_alpha=1.0, log=lambda *a: None)
                x = np.asarray(bits[:r["n_orig"]], dtype=float)
                lhs = r["inst"].lhs_init(x)
                vv = r["inst"].viol(lhs)
                nbad = int((vv > r["inst"].tol).sum())
                obj = float(r["inst"].c @ x) + r["inst"].obj_const
                emit("%-12s %-8s %-12.6g %-10s %-12d %.1f"
                     % (r["name"], r["tag"], obj,
                        "是" if nbad == 0 else "否", nbad, wall))
            except Exception as ex:
                emit("%-12s %-8s 求解失败: %s" % (r["name"], r["tag"], str(ex)[:60]))

    emit("对比结束 " + time.strftime("%H:%M:%S"))
    out.close()


if __name__ == "__main__":
    main()
