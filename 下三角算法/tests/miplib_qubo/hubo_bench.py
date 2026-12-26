# -*- coding: utf-8 -*-
"""
HUBO 效率对比实验
=================================================
规模阶梯（真实 MIPLIB 实例抽取的子问题，变量数 10/12/14/16），
四种方法同台：
  A. brute  : 我们的 HUBO 编码 + 经典可靠算法（numpy 分块穷举，精确）
  B. cbc    : CBC（Coin-or Branch and Cut）直接解原始子问题（精确）
  C. sa_hubo: 经典单点 Metropolis SA + 重启，直接在高阶 HUBO 上
              （"现有经典算法"基准，不依赖我们的编码也可以做，
               但这里用它检验：同样的罚项结构下，朴素 SA 行不行）
  D. ours   : 我们的迭代消元投票 SA（solve_qubo，二次化 QUBO 路线）

指标：耗时、解的 x 部分可行性、目标 gap（参照 CBC 精确最优）。
结果落盘 hubo_bench.json / hubo_bench.md。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import miplib_sa_test as core                     # noqa: E402
from hubo_build import build_hybrid_hubo          # noqa: E402
from hybrid_build import build_hybrid_qubo        # noqa: E402
from hubo_solver import brute_hubo, sa_hubo       # noqa: E402
from verify_simplex_small import extract_sub      # noqa: E402
from verify_hubo import row_views                 # noqa: E402

CASES = [
    ("sorrell7",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("f2000",      r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("circ10-3",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("d20200",     r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("ex1010-pi",  r"D:\玻色\下三角算法\tests\miplib_run2"),
]
SIZES = (10, 12, 14, 16)
SEEDS = (1, 2)
SA_BUDGET = 3.0        # 每个启发式方法的秒预算
BRUTE_LIMIT = 20       # 穷举变量上限


def solve_cbc(sub, views, max_seconds=60):
    """CBC 精确解原始子问题，返回 (obj 或 None, 状态, 耗时)"""
    try:
        import mip
        t0 = time.time()
        mdl = mip.Model()
        mdl.verbose = 0
        mdl.preprocess = 0
        xs = [mdl.add_var(var_type=mip.BINARY) for _ in range(sub.n)]
        for cols, vals, (lb, ub) in views:
            if cols is None:
                continue
            expr = mip.xsum(vals[j] * xs[int(cols[j])]
                            for j in range(cols.size))
            if np.isfinite(lb) and np.isfinite(ub) and abs(ub - lb) < 1e-12:
                mdl += expr == lb
            else:
                if np.isfinite(lb):
                    mdl += expr >= lb
                if np.isfinite(ub):
                    mdl += expr <= ub
        mdl.objective = mip.xsum(float(sub.c[i]) * xs[i]
                                 for i in range(sub.n)) + sub.obj_const
        st = mdl.optimize(max_seconds=max_seconds)
        el = time.time() - t0
        if st == mip.OptimizationStatus.OPTIMAL:
            return float(mdl.objective_value), "OPTIMAL", el
        if st == mip.OptimizationStatus.FEASIBLE:
            return float(mdl.objective_value), "FEASIBLE", el
        return None, str(st), el
    except Exception as ex:
        return None, "ERR:" + repr(ex)[:60], 0.0


def check_x(sub, x):
    lhs = sub.lhs_init(np.asarray(x, dtype=np.float64))
    nbad = int((sub.viol(lhs) > sub.tol).sum())
    obj = float(sub.c @ x) + sub.obj_const
    return nbad, obj


def main():
    rows = []
    for name, d in CASES:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            print("%-12s 文件缺失" % name)
            continue
        inst_full = core.Instance(name, p)
        for mv in SIZES:
            for sd in SEEDS:
                sub = extract_sub(inst_full, max_vars=mv, seed=sd)
                if sub is None:
                    continue
                views = row_views(sub)
                t0 = time.time()
                hb = build_hybrid_hubo(sub)
                t_hubo = time.time() - t0
                t0 = time.time()
                q = build_hybrid_qubo(sub)
                t_qubo = time.time() - t0

                # 参照：CBC 精确
                ref, st_cbc, t_cbc = solve_cbc(sub, views)
                if ref is None:
                    continue          # 无参照的用例无意义，跳过

                # A. 穷举（限规模）
                row = dict(name=name, mv=mv, seed=sd, n=sub.n,
                           n_hubo=hb["n_total"], n_qubo=q["n_total"],
                           terms=hb["stats"]["n_terms"],
                           deg_max=hb["stats"]["deg_max"],
                           t_build_hubo=round(t_hubo, 4),
                           t_build_qubo=round(t_qubo, 4),
                           ref=ref, cbc_status=st_cbc)
                if hb["n_total"] <= BRUTE_LIMIT:
                    t0 = time.time()
                    bits, bestE, _ = brute_hubo(hb["terms"], hb["const"],
                                                hb["n_total"])
                    t_br = time.time() - t0
                    nbad, obj = check_x(sub, bits[:sub.n])
                    row["brute"] = dict(t=round(t_br, 4), obj=obj,
                                        nbad=nbad,
                                        ok=(nbad == 0
                                            and abs(obj - ref) < 1e-6))
                # B. CBC
                row["cbc"] = dict(t=round(t_cbc, 4), obj=ref,
                                  status=st_cbc)
                # C. 经典 SA on HUBO
                t0 = time.time()
                bx, bE, _nfl = sa_hubo(hb["terms"], hb["const"],
                                       hb["n_total"], budget_s=SA_BUDGET,
                                       seed=42)
                t_sa = time.time() - t0
                nbad, obj = check_x(sub, bx[:sub.n] if bx is not None else
                                    np.zeros(sub.n))
                row["sa_hubo"] = dict(t=round(t_sa, 3), obj=obj, nbad=nbad,
                                      E=(None if bE is None else float(bE)))
                # D. 我们的迭代消元 SA（QUBO 路线）
                try:
                    from run_qubo_sa import solve_qubo
                    bits_q, _E, _cst, _rnd, t_ours = solve_qubo(
                        q["h"], q["Q"], budget_s=SA_BUDGET, seed=42,
                        verbose=False)
                    nbad, obj = check_x(sub, bits_q[:sub.n])
                    row["ours"] = dict(t=round(t_ours, 3), obj=obj, nbad=nbad)
                except Exception as ex:
                    row["ours"] = dict(err=repr(ex)[:120])
                rows.append(row)
                print("%-11s mv=%-2d s%d | n=%-2d Hubo=%-3d Qubo=%-3d "
                      "terms=%-5d | cbc=%.6g@%.2fs %s | saH=%.6g/%d "
                      "| ours=%.6g/%d"
                      % (name.split("-")[0], mv, sd, sub.n, hb["n_total"],
                         q["n_total"], hb["stats"]["n_terms"],
                         ref, t_cbc, st_cbc,
                         row["sa_hubo"]["obj"], row["sa_hubo"]["nbad"],
                         row["ours"].get("obj", float("nan")),
                         row["ours"].get("nbad", -1)))
                sys.stdout.flush()
                with open(os.path.join(os.path.dirname(
                        os.path.abspath(__file__)), "hubo_bench.json"),
                        "w", encoding="utf-8") as f:
                    json.dump(rows, f, ensure_ascii=False, indent=1)

    # ── 汇总 ──
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "hubo_bench.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("# HUBO 罚项正确性 + 效率对比（小规模子问题）\n\n")
        f.write("方法：A brute=HUBO 分块穷举（精确）；B CBC=精确解原子问题；"
                "C sa_hubo=经典单点 SA（高阶 HUBO 上，预算 %.0fs）；"
                "D ours=迭代消元投票 SA（二次化 QUBO，预算 %.0fs）。\n\n"
                % (SA_BUDGET, SA_BUDGET))
        f.write("| 实例 | n | HUBO变量 | QUBO变量 | 项数 | 最高阶 | "
                "brute(s) | CBC(s) | saH gap% | saH违 | ours gap% | ours违 | "
                "brute正确 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        n_ok_br = n_br = 0
        for r in rows:
            ref = r["ref"]
            gap = lambda o: ("%+.2f" % ((o - ref) / max(abs(ref), 1e-9)
                                        * 100))
            br = r.get("brute")
            if br:
                n_br += 1
                n_ok_br += br["ok"]
            f.write("| %s#%d(mv%d) | %d | %d | %d | %d | %d | %s | %.2f | "
                    "%s | %d | %s | %d | %s |\n"
                    % (r["name"], r["seed"], r["mv"], r["n"], r["n_hubo"],
                       r["n_qubo"], r["terms"], r["deg_max"],
                       ("%.2f" % br["t"]) if br else "-",
                       r["cbc"]["t"],
                       gap(r["sa_hubo"]["obj"]), r["sa_hubo"]["nbad"],
                       (gap(r["ours"]["obj"]) if "obj" in r["ours"] else "ERR"),
                       r["ours"].get("nbad", -1),
                       (str(br["ok"]) if br else "-")))
        f.write("\n穷举验证 brute 正确 %d/%d（HUBO 最优=CBC 最优且可行）。\n"
                % (n_ok_br, n_br))
    print("写入", out)


if __name__ == "__main__":
    main()
