# -*- coding: utf-8 -*-
"""
LNS 改进器（Large Neighborhood Search：破坏 + 重建）
====================================================
针对"全局 SA 无法在已有可行解上继续改进"的问题：
  全局退火在紧约束实例上几乎不接受任何移动（一翻转就破约束），
  有效做法是**只放开一小块变量**做局部再优化，其余变量冻结。

每轮迭代：
  1. 破坏：随机选 r 行（r ~ U[lo, hi]），取其变量并集作为自由集 F（限幅）
  2. 重建：在 F 上做短程 SA / 局部搜索（其他变量冻结），罚项用逐行 λ
  3. 接受：得到更优的可行解则更新最优（精英保留）

用法：
  python lns_improve.py --dir D:\\玻色\\下三角算法\\tests\\miplib_run4 \
      --instances ramos3,d20200 --budget 300 [--seed 1]
结果：<dir>/lns_results.md，进度 <dir>/lns_progress.json
"""
import argparse
import io
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import miplib_sa_test as core      # noqa: E402

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")


def lns(inst, x, budget, rng, lamv, T0_frac=0.3, row_lo=4, row_hi=40,
        free_cap=400, prog=None, name=""):
    """在可行解 x 上做 LNS，返回 (best_obj, best_x, moves)"""
    cs, ce = inst.col_start[:-1], inst.col_start[1:]
    rcs, rce = inst.row_start[:-1], inst.row_start[1:]
    lhs = inst.lhs_init(x)
    v = inst.viol(lhs)
    obj = float(inst.c @ x)
    best_obj, best_x = obj, x.copy()
    t_end = time.time() + budget
    moves = 0
    it = 0
    cmax = max(1.0, inst.cmax)

    while time.time() < t_end:
        it += 1
        # ── 1. 破坏：随机行 → 自由变量集 ──
        r = int(rng.integers(row_lo, row_hi + 1))
        rows = rng.choice(inst.m, size=min(r, inst.m), replace=False)
        free_parts = [inst.ci_r[rcs[rr]:rce[rr]] for rr in rows]
        free = np.unique(np.concatenate(free_parts)) if free_parts else \
            np.array([], dtype=np.int64)
        if free.size == 0:
            continue
        if free.size > free_cap:
            free = rng.choice(free, free_cap, replace=False)
        # ── 2. 重建：自由集内短程 SA ──
        T = T0_frac * cmax
        Tmin = 1e-3 * cmax
        steps = max(200, 40 * free.size)
        alpha = (Tmin / T) ** (1.0 / steps)
        for _ in range(steps):
            k = int(free[rng.integers(free.size)])
            sgn = 1 - 2 * x[k]
            seg = slice(cs[k], ce[k])
            rws, aws = inst.ri[seg], inst.av[seg] * sgn
            old = v[rws]
            nv = core._viol_at(inst, lhs[rws] + aws, rws)
            dE = inst.c[k] * sgn + float((lamv[rws] * (nv * nv - old * old)).sum())
            if dE <= 0 or rng.random() < math.exp(-dE / T):
                x[k] ^= 1
                lhs[rws] += aws
                v[rws] = nv
                obj += inst.c[k] * sgn
                moves += 1
                if float(v.sum()) <= inst.tol and obj < best_obj - 1e-12:
                    best_obj, best_x = obj, x.copy()
            T *= alpha
        # ── 3. 接受准则：更优则保留，否则以小幅概率回退到当前最优 ──
        tv = float(v.sum())
        if tv > inst.tol or obj > best_obj + 1e-9:
            if rng.random() < 0.5:          # 部分回退，保持多样性
                x[:] = best_x
                lhs[:] = inst.lhs_init(x)
                v[:] = inst.viol(lhs)
                obj = float(inst.c @ x)
        if prog is not None and it % 20 == 0:
            prog(name, it, best_obj, tv, moves)
    return best_obj, best_x, moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--use", default="best", choices=["best", "cbc"])
    a = ap.parse_args()
    DIR = a.dir
    names = [n.strip() for n in a.instances.split(",") if n.strip()]
    core.DIR = DIR
    PROG = os.path.join(DIR, "lns_progress.json")
    solu = core.load_solu()

    rows = []
    for i, name in enumerate(names):
        inst = core.Instance(name, os.path.join(DIR, name + ".mps"))
        rng = np.random.default_rng(a.seed + 101 * i)
        # 初值：优先用已有最优解，其次 CBC 解
        x0 = None
        for cand in ([os.path.join(DIR, "best_%s.npy" % name)]
                     + ([os.path.join(DIR, "cbc_%s.npy" % name)]
                        if a.use == "cbc" else [])):
            if os.path.exists(cand):
                xx = np.load(cand)
                if xx.size == inst.n:
                    x0 = xx
                    break
        if x0 is None:
            print("[%s] 无可用初值，跳过" % name)
            continue
        lamv = inst.lam_row
        ref = solu.get(name)
        base_obj = float(inst.c @ x0)
        if not inst.minimize:
            base_obj = -base_obj
        base_obj = base_obj + inst.obj_const
        print("[%s] 初值 %.8g  纸面 %s  预算 %ds"
              % (name, base_obj, (ref[1] if ref else "-"), a.budget))

        def prog(nm, it, best, viol, moves):
            with open(PROG, "w", encoding="utf-8") as f:
                json.dump({"updated": datetime.now().isoformat(),
                           "instance": nm, "iter": int(it),
                           "best_obj": best, "viol": round(viol, 6),
                           "moves": int(moves)}, f, ensure_ascii=False)

        t0 = time.time()
        best_obj, best_x, moves = lns(inst, x0.copy(), a.budget, rng, lamv,
                                      prog=prog, name=name)
        wall = time.time() - t0
        val = float(best_obj)
        if not inst.minimize:
            val = -val
        val = val + inst.obj_const
        # 独立复算可行性
        lhs = inst.lhs_init(best_x)
        vv = inst.viol(lhs)
        nbad = int((vv > inst.tol).sum())
        if nbad == 0:
            np.save(os.path.join(DIR, "lns_%s.npy" % name), best_x)
        gap = None
        if ref and ref[1]:
            gap = (val - ref[1]) / abs(ref[1]) * 100
        rows.append(dict(name=name, base=base_obj, obj=val, paper=ref[1] if ref
                         else None, tag=ref[0] if ref else "-", gap=gap,
                         nbad=nbad, moves=moves, wall=round(wall),
                         vars=inst.n, cons=inst.m))
        print("[%s] LNS 结果 %.8g  违反行数 %d  移动 %d  耗时 %ds  纸面 %s"
              % (name, val, nbad, moves, wall, ref[1] if ref else "-"))

    lines = ["# LNS 改进结果", "",
             "生成时间：%s" % datetime.now().isoformat(),
             "策略：破坏(随机行) + 重建(自由集内短程SA) + 精英保留", "",
             "| 实例 | 初值 | LNS结果 | 纸面最优 | 状态 | gap% | 违反行数 | 移动数 | 耗时s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = "-" if r["gap"] is None else "%.3f" % r["gap"]
        lines.append("| %s | %.8g | %.8g | %s | %s | %s | %d | %d | %d |"
                     % (r["name"], r["base"], r["obj"], r["paper"], r["tag"],
                        g, r["nbad"], r["moves"], r["wall"]))
    with open(os.path.join(DIR, "lns_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("结果写入", os.path.join(DIR, "lns_results.md"))


if __name__ == "__main__":
    main()
