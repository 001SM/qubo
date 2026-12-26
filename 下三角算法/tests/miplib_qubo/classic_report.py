# -*- coding: utf-8 -*-
"""
HUBO 经典求解器对比 —— 汇总报告生成
用法：python classic_report.py   （读取 classic_rows*.jsonl → classic_results.md）

注意：部分子问题的 CBC 精确参照为 0（目标函数下界就是 0），此时
gap% = (obj-0)/max(|0|,1e-9) 会炸成 1e11 量级，属于口径陷阱。
这类行统一从 gap 统计中剔除，单独计数，避免把平均值毁掉。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
OUT_F = os.path.join(DIR, "classic_results.md")
REF_ZERO_TOL = 1e-9

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def load_rows():
    """合并所有 classic_rows*.jsonl（主实验 + 并行 worker），按 key 去重"""
    import glob
    rows, seen = [], set()
    for fp in sorted(glob.glob(os.path.join(DIR, "classic_rows*.jsonl"))):
        tag = os.path.basename(fp)[len("classic_rows"):-len(".jsonl")]
        with open(fp, encoding="utf-8") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                r["src"] = tag or "main"
                if r["key"] in seen:
                    continue
                seen.add(r["key"])
                rows.append(r)
    return rows


def gap_valid(r):
    """CBC 参照为 0 时 gap% 无意义，剔除"""
    return abs(float(r.get("ref") or 0.0)) > REF_ZERO_TOL


def gaps_of(rs):
    return [float(r["gap"]) for r in rs if gap_valid(r)]


def hits_of(rs):
    return sum(1 for r in rs
               if r["nbad"] == 0 and abs(float(r["gap"])) < 1e-6)


def main():
    rows = load_rows()
    ok = [r for r in rows if "err" not in r]
    n_err = len(rows) - len(ok)
    n_ref0 = sum(1 for r in ok if not gap_valid(r))
    srcs = sorted({r.get("src", "main") for r in rows})
    with open(OUT_F, "w", encoding="utf-8") as f:
        f.write("# HUBO 经典求解器对比（实时汇总）\n\n")
        f.write("预算/任务 1200s；4 求解器 × 2 种子；gap 参照 CBC 精确最优。\n")
        f.write("数据源：%s。已完成任务 %d（错误 %d）。\n"
                % ("+".join(srcs), len(rows), n_err))
        f.write("其中 CBC 参照=0 的任务 %d 条，gap%% 无定义，已从 gap 统计中剔除"
                "（这些任务只看「是否命中最优」，即 obj==0 且无违反行）。\n\n"
                % n_ref0)

        # 总览
        f.write("## 按求解器汇总\n\n")
        f.write("| 求解器 | 任务数 | 命中精确最优 | 平均gap% | 中位gap% | "
                "最差gap% | 不可行任务数 | 平均重启 |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for s in ("greedy", "sa", "tabu", "ils"):
            rs = [r for r in ok if r["solver"] == s]
            if not rs:
                continue
            g = gaps_of(rs)
            hit = hits_of(rs)
            infeas = sum(1 for r in rs if r["nbad"] > 0)
            f.write("| %s | %d | %d (%.0f%%) | %s | %s | %s | %d | %.0f |\n"
                    % (s, len(rs), hit, hit / len(rs) * 100,
                       ("%+.2f" % float(np.mean(g))) if g else "n/a",
                       ("%+.2f" % float(np.median(g))) if g else "n/a",
                       ("%+.2f" % float(np.max(g))) if g else "n/a",
                       infeas,
                       float(np.mean([r["n_restart"] for r in rs]))))

        # 按实例 × 规模
        f.write("\n## 按实例 × 规模（gap%，违行数）\n\n")
        f.write("单元格格式：平均gap% (命中数/任务数，违N)。ref=0 的实例标 `ref=0`。\n\n")
        keys = []
        for r in ok:
            k = (r["name"], r["mv"])
            if k not in keys:
                keys.append(k)
        keys.sort()
        f.write("| 实例 | mv | CBC最优(参照) | greedy | sa | tabu | ils |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for (name, mv) in keys:
            rs = [r for r in ok if r["name"] == name and r["mv"] == mv]
            if not rs:
                continue
            ref = rs[0]["ref"]
            cells = []
            for s in ("greedy", "sa", "tabu", "ils"):
                ss = [r for r in rs if r["solver"] == s]
                if not ss:
                    cells.append("-")
                    continue
                hit = hits_of(ss)
                worst_bad = max(r["nbad"] for r in ss)
                gg = gaps_of(ss)
                cells.append("%s (%d/%d%s)"
                             % (("%+.2f" % float(np.mean(gg))) if gg else "n/a",
                                hit, len(ss),
                                ("，违%d" % worst_bad) if worst_bad else ""))
            f.write("| %s | %d | %.6g | %s |\n"
                    % (name, mv, ref, " | ".join(cells)))

        # 规模趋势
        f.write("\n## 规模趋势（各求解器平均gap% 随 mv）\n\n")
        mvs = sorted({r["mv"] for r in ok})
        f.write("| mv | n均值 | 项数均值 | " + " | ".join(
            s for s in ("greedy", "sa", "tabu", "ils")) + " |\n")
        f.write("|---|---|---|" + "---|" * 4 + "\n")
        for mv in mvs:
            rs = [r for r in ok if r["mv"] == mv]
            if not rs:
                continue
            cells = []
            for s in ("greedy", "sa", "tabu", "ils"):
                gg = gaps_of([r for r in rs if r["solver"] == s])
                cells.append(("%+.2f" % float(np.mean(gg))) if gg else "-")
            f.write("| %d | %.0f | %.0f | %s |\n"
                    % (mv, float(np.mean([r["n"] for r in rs])),
                       float(np.mean([r["terms"] for r in rs])),
                       " | ".join(cells)))
    print("报告已写入", OUT_F)


if __name__ == "__main__":
    main()
