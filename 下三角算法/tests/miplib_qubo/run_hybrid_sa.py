# -*- coding: utf-8 -*-
"""
MIPLIB 真实算例测试：混合编码（strict e_K + 松弛兜底）× 迭代消元 SA
====================================================================
对每个实例：
  MPS → build_hybrid_qubo（strict 优先、跳过侧 unary/binary 松弛兜底）
      → solve_qubo（稀疏迭代消元全局退火）
      → 还原原始变量 → 独立校验约束 → 目标值 / gap（对照 MIPLIB 权威值）
结果追加写入 hybrid_results.md，过程日志写 hybrid_run.log。
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\合并退火")
sys.path.insert(0, r"D:\玻色\合并退火\qaoa_versions")
sys.path.insert(0, r"D:\玻色\合并退火\sa_versions")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 注意：不要在此处包装 sys.stdout —— run_qubo_sa 导入时会统一包装，
# 双重包装会因旧 wrapper 被 GC 关闭底层 buffer 而报 I/O closed。

import miplib_sa_test as core                    # noqa: E402
from hybrid_build import build_hybrid_qubo       # noqa: E402
from run_qubo_sa import solve_qubo               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = {
    "sorrell7":   os.path.join(HERE),
    "ramos3":     os.path.join(HERE),
    "circ10-3":   os.path.join(HERE),
    "f2000":      r"D:\玻色\下三角算法\tests\miplib_run2",
    "d20200":     r"D:\玻色\下三角算法\tests\miplib_run2",
    "t1722":      r"D:\玻色\下三角算法\tests\miplib_run2",
    "ex1010-pi":  r"D:\玻色\下三角算法\tests\miplib_run2",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="")
    ap.add_argument("--slack", default="binary", choices=["unary", "binary"])
    ap.add_argument("--budget", type=int, default=180)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--steps-cap", type=int, default=150_000)
    a = ap.parse_args()

    names = ([x.strip() for x in a.instances.split(",") if x.strip()]
             if a.instances else list(DIRS))
    LOGF = open(os.path.join(HERE, "hybrid_run.log"), "a", encoding="utf-8")

    def plog(msg):
        print(msg, flush=True)
        LOGF.write(msg + "\n")
        LOGF.flush()

    rows = []
    for name in names:
        d = DIRS.get(name)
        p = os.path.join(d, name + ".mps") if d else None
        if not d or not os.path.exists(p):
            plog(f"===== {name} ===== 文件缺失，跳过")
            continue
        core.DIR = d
        solu = core.load_solu()
        plog(f"\n{'='*60}\n===== {name} =====  {time.strftime('%H:%M:%S')}")
        t0 = time.time()
        inst = core.Instance(name, p)
        plog(f"  解析 {inst.parse_s:.0f}s  原变量 {inst.n}  行 {inst.m}  "
             f"minimize={inst.minimize}")
        q = build_hybrid_qubo(inst, mode="strict", slack=a.slack,
                              progress=plog)
        plog(f"  编码 {time.time()-t0:.0f}s  严格侧 {q['rows_ok']}  "
             f"兜底侧 {q['rows_fb']}  K超限/超项数 {q['rows_ovf']}  "
             f"跳过 {q['rows_skip']}  "
             f"松弛变量 {q['n_slack']}  辅助 {q['n_aux']}  "
             f"QUBO {q['n_total']}  耦合 {q['nnz']}  "
             f"K中位 {q['stats']['K_med']:.0f} Kmax {q['stats']['K_max']}")
        t1 = time.time()
        bits, energy, const_term, rnd, wall = solve_qubo(
            q["h"], q["Q"], budget_s=a.budget, seed=a.seed,
            max_rounds=a.max_rounds, steps_cap=a.steps_cap, log=plog)
        x_orig = bits[:q["n_orig"]]
        lhs = inst.lhs_init(x_orig)
        vv = inst.viol(lhs)
        nbad = int((vv > inst.tol).sum())
        obj_val = float(inst.c @ x_orig)
        if not inst.minimize:
            obj_val = -obj_val
        obj_val = obj_val + inst.obj_const
        ref = solu.get(name)
        gap = None
        if ref and ref[1]:
            gap = (obj_val - ref[1]) / abs(ref[1]) * 100
        feas = "严格可行" if nbad == 0 else f"不可行（违反 {nbad}/{inst.m} 行）"
        plog(f"  SA 能量 {energy:.6g}（+常数 {const_term:.6g}）轮数 {rnd} "
             f"耗时 {wall:.0f}s")
        plog(f"  原始空间目标 = {obj_val:.8g}  纸面 "
             f"{ref[1] if ref else '-'}({ref[0] if ref else '-'})  gap "
             f"{'-' if gap is None else f'{gap:.3f}%'}")
        plog(f"  独立校验：{feas}，总违约 {float(vv.sum()):.3g}")
        rows.append(dict(name=name, n_orig=q["n_orig"], n_slack=q["n_slack"],
                         n_aux=q["n_aux"], n_total=q["n_total"], nnz=q["nnz"],
                         n_strict=q["rows_ok"], n_fb=q["rows_fb"],
                         n_skip=q["rows_skip"], obj=obj_val,
                         paper=ref[1] if ref else None,
                         tag=ref[0] if ref else "-", gap=gap, nbad=nbad,
                         wall=round(wall), rnd=rnd,
                         build=round(time.time() - t0 - wall)))

    lines = ["# 混合编码（strict + 松弛兜底）× 迭代消元 SA 结果", "",
             f"编码：strict e_K 优先、跳过侧 {a.slack} 松弛兜底；"
             f"SA 预算 {a.budget}s/实例；seed={a.seed}", "",
             "| 实例 | 原变量 | 松弛 | 辅助 | QUBO规模 | 耦合数 | 严格侧 | 兜底侧 | 跳过 | "
             "编码s | SA s | 目标值 | 纸面最优 | 状态 | gap% | 违反行数 | 轮数 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = "-" if r["gap"] is None else f"{r['gap']:.3f}"
        lines.append(
            f"| {r['name']} | {r['n_orig']} | {r['n_slack']} | {r['n_aux']} | "
            f"{r['n_total']} | {r['nnz']} | {r['n_strict']} | {r['n_fb']} | "
            f"{r['n_skip']} | {r['build']} | {r['wall']} | {r['obj']:.8g} | "
            f"{r['paper']} | {r['tag']} | {g} | {r['nbad']} | {r['rnd']} |")
    out = os.path.join(HERE, "hybrid_results.md")
    with open(out, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
    plog("\n结果追加写入 " + out)


if __name__ == "__main__":
    main()
