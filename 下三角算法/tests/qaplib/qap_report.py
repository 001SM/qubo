# -*- coding: utf-8 -*-
"""
汇总所有并行 worker 的 QAP 结果（qap_rows*.jsonl）→ qap_results.md

四个求解器族（同一份 HUBO、同一能量口径，分开统计便于对照）：
  · perm      基线：排列多面体 + swap 邻域，17 实例，budget 600s
  · hubo      基线对照：通用 HUBO（随机起步 + 单点翻转），17 实例
  · perm@deep 深跑：同 perm 族但 budget 2400s，专攻 6 个未命中实例
  · perm@wide 加宽：perm 族，28 个新增认证实例，budget 600s

用法：python qap_report.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DIR = os.path.dirname(os.path.abspath(__file__))
OUT_F = os.path.join(DIR, "qap_results.md")
OPT_F = os.path.join(DIR, "qap_opt.json")

MODE_NAME = {
    "perm": "perm（可行初始化 + swap 邻域）· 17 实例 · 600s",
    "hubo": "hubo（通用 HUBO：随机起步 + 单点翻转）· 17 实例 · 600s",
    "perm@deep": "perm · 深跑 2400s · 6 个基线未命中实例",
    "perm@wide": "perm · 加宽 · 28 个新增认证实例 · 600s",
}
MODE_ORDER = ("perm", "hubo", "perm@deep", "perm@wide")

N_SOLVER_SEEDS = 2          # 求解器内部随机种子数
BASE = ("nug12", "nug14", "nug15", "nug18", "nug20", "nug22", "nug24",
        "nug25", "nug27", "nug30", "chr18a", "tai20a", "tai25a", "scr20",
        "rou20", "had20", "tho30")
DEEP = ("chr18a", "rou20", "tai20a", "tai25a", "tho30", "nug30")


def r_n(nm):
    return int("".join(c for c in nm if c.isdigit()) or 0)


def wide_names():
    if os.path.exists(OPT_F):
        with open(OPT_F, encoding="utf-8") as f:
            return tuple(sorted(json.load(f)))
    return ()


def expected_names(mode):
    if mode == "perm@deep":
        return DEEP
    if mode == "perm@wide":
        return wide_names()
    return BASE


def expected_tasks(mode, solvers):
    """该族应有任务数 = 实例数 × 求解器数 × 种子数"""
    return len(expected_names(mode)) * len(solvers) * N_SOLVER_SEEDS


def load_rows():
    rows, seen = [], set()
    for fp in sorted(glob.glob(os.path.join(DIR, "qap_rows*.jsonl"))):
        for ln in open(fp, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except Exception:
                continue
            k = r.get("key")
            if not k or k in seen:
                continue
            seen.add(k)
            r.setdefault("mode", "hubo" if k.count("|") == 2 else "?")
            r["_src"] = os.path.basename(fp).replace(
                "qap_rows", "").replace(".jsonl", "") or "main"
            rows.append(r)
    return rows


def stats_line(f, rs):
    gE = sorted(r["gapE"] for r in rs)
    g = sorted(r["gap"] for r in rs if r["obj"] is not None)
    nhit = sum(1 for r in rs if r["feas"] and abs(r["gap"]) < 1e-6)
    f.write("| %d | %d | %d | %d | %s | %s |\n"
            % (len(rs), sum(1 for r in rs if r["feas"]),
               nhit,
               sum(1 for r in rs if not r.get("e_ok", True)),
               ("%+.3f%%" % g[0]) if g else "-",
               ("%+.3f%%" % g[len(g) // 2]) if g else "-"))


def section(f, mode, ok, solvers):
    """写一个求解器族的完整章节"""
    rs_m = [r for r in ok if r["mode"] == mode]
    if not rs_m:
        return
    f.write("\n## 求解器族 = %s（%d/%d 条）\n\n"
            % (MODE_NAME.get(mode, mode), len(rs_m),
               expected_tasks(mode, solvers)))
    f.write("| 求解器 | 任务 | 可行 | 命中 OPT | E口径不一致 | "
            "gap 最优 | gap 中位 |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for s in solvers:
        rs = [r for r in rs_m if r["solver"] == s]
        if rs:
            f.write("| %s " % s)
            stats_line(f, rs)
    f.write("| **合计** ")
    stats_line(f, rs_m)

    # 逐实例 × 求解器：可行解 gap 最小
    names = sorted({r["name"] for r in rs_m}, key=lambda nm: (r_n(nm), nm))
    f.write("\n### 逐实例 × 求解器（可行解 gap%% 最小；✗=全部不可行）\n\n")
    f.write("| 实例 | n | 变量 | 项数 | OPT | λ | "
            + " | ".join(solvers) + " |\n")
    f.write("|---|---|---|---|---" + "|---" * len(solvers) + "|\n")
    for nm in names:
        rs = [r for r in rs_m if r["name"] == nm]
        r0 = rs[0]
        cells = []
        for s in solvers:
            g = [r["gap"] for r in rs
                 if r["solver"] == s and r["obj"] is not None]
            nf = sum(1 for r in rs if r["solver"] == s and r["feas"])
            nt = sum(1 for r in rs if r["solver"] == s)
            cells.append(("%+.2f" % min(g)) if g else "✗%d/%d" % (nf, nt))
        f.write("| %s | %d | %d | %d | %.6g | %.4g | %s |\n"
                % (nm, r0["n"], r0["nvars"], r0["terms"],
                   r0["opt"], r0["lam"], " | ".join(cells)))

    # 未命中明细
    bad = [r for r in rs_m if not (r["feas"] and abs(r["gap"]) < 1e-6)]
    f.write("\n### 未命中认证最优（%d 条，按 gapE 排序前 40）\n\n"
            % len(bad))
    if bad:
        f.write("| key | gapE% | gap% | 可行 | E | obj | 重启 | 翻转 |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in sorted(bad, key=lambda x: -x["gapE"])[:40]:
            f.write("| %s | %+.3f | %s | %s | %.8g | %s | %d | %d |\n"
                    % (r["key"], r["gapE"],
                       ("%+.3f" % r["gap"]) if r["obj"] is not None else "-",
                       r["feas"], r["E"],
                       ("%.6g" % r["obj"]) if r["obj"] is not None else "-",
                       r["n_restart"], r["n_flip"]))
    else:
        f.write("（全部命中）\n")


def deep_vs_base(f, ok):
    """深跑 2400s 与基线 600s 在同一批实例上的逐条对照"""
    base, deep = [], {}
    for r in ok:
        if r["mode"] == "perm" and r["name"] in DEEP:
            base.append(r)
        elif r["mode"] == "perm@deep":
            deep[r["key"].replace("perm@deep", "perm")] = r
    if not base or not deep:
        return
    f.write("\n## 深跑 vs 基线（同 6 实例、同求解器、同种子；预算 600s → 2400s）\n\n")
    f.write("| key | 基线 gap% (600s) | 深跑 gap% (2400s) | 改善 | 基线重启 | 深跑重启 |\n")
    f.write("|---|---|---|---|---|---|\n")
    n_imp = n_same = n_worse = 0
    for r in sorted(base, key=lambda x: (r_n(x["name"]), x["name"],
                                         x["solver"], x["seed"])):
        d = deep.get(r["key"])
        if d is None:
            continue
        g0, g1 = r["gap"], d["gap"]
        if g0 is None or g1 is None:
            continue
        diff = g0 - g1
        if diff > 1e-9:
            tag, n_imp = "**改善**", n_imp + 1
        elif diff < -1e-9:
            tag, n_worse = "变差", n_worse + 1
        else:
            tag, n_same = "持平", n_same + 1
        f.write("| %s | %+.3f | %+.3f | %s %+.3f | %d | %d |\n"
                % (r["key"], g0, g1, tag, diff,
                   r["n_restart"], d["n_restart"]))
    f.write("\n小计：改善 %d 条、持平 %d 条、变差 %d 条\n" % (n_imp, n_same, n_worse))


def main():
    rows = load_rows()
    ok = [r for r in rows if "err" not in r]
    n_err = len(rows) - len(ok)
    solvers = sorted({r["solver"] for r in ok})
    present = {r["mode"] for r in ok}
    modes = [m for m in MODE_ORDER if m in present] + \
            sorted(present - set(MODE_ORDER))
    n_expect = sum(expected_tasks(m, solvers) for m in modes)

    with open(OUT_F, "w", encoding="utf-8") as f:
        f.write("# QAPLIB 认证难题 × 经典求解器（HUBO，不二次化）\n\n")
        f.write("参照 = QAPLIB 官方认证最优值 OPT（无 CBC 依赖）。"
                "gapE = (E-OPT)/OPT（HUBO 真能量口径）；"
                "gap = 可行解目标相对 OPT。\n")
        f.write("E 一律由 `HuboModel.energy` 复核（'E口径不一致' 列统计 "
                "|E_model - obj| 超容差的条数，应为 0）。\n\n")
        f.write("已完成 **%d/%d** 任务（错误 %d）。"
                "实例合计 45 个（17 原有 + 28 扩充，`qap_opt.json`）。\n\n"
                % (len(rows), n_expect, n_err))
        f.write("| 族 | 用途 | 实例 | 预算 |\n|---|---|---|---|\n")
        f.write("| perm | 主结果：结构感知（swap 邻域） | 17 | 600s |\n")
        f.write("| hubo | 对照组：通用 HUBO（单点翻转） | 17 | 600s |\n")
        f.write("| perm@deep | 未命中实例加大预算复跑 | 6 | 2400s |\n")
        f.write("| perm@wide | 新增 28 认证实例 | 28 | 600s |\n")

        for mode in modes:
            section(f, mode, ok, solvers)

        deep_vs_base(f, ok)

    print("written", OUT_F, "rows", len(rows))
    for mode in modes:
        rs_m = [r for r in ok if r["mode"] == mode]
        nhit = sum(1 for r in rs_m if r["feas"] and abs(r["gap"]) < 1e-6)
        print("  %-10s 任务 %d/%d 可行 %d 命中OPT %d"
              % (mode, len(rs_m), expected_tasks(mode, solvers),
                 sum(1 for r in rs_m if r["feas"]), nhit))


if __name__ == "__main__":
    main()
