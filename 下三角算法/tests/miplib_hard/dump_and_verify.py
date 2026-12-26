# -*- coding: utf-8 -*-
"""
把求解器保存的最优解（best_<inst>.npy，求解器空间）还原为原始变量空间的 .sol，
再用独立校验器（verify_sol.py，独立 MPS 解析 + 独立复算）判定可行性。

用法：python dump_and_verify.py <dir> <inst1,inst2,...>
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import miplib_sa_test as core      # noqa: E402
import verify_sol                  # noqa: E402

DIR = sys.argv[1]
NAMES = [n.strip() for n in sys.argv[2].split(",") if n.strip()]
PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))

REPORT = os.path.join(DIR, "verification_report.md")
lines = ["# 独立校验报告（verify_sol.py：独立 MPS 解析 + 独立复算）", "",
         "校验器已用官方解做过正例/负例自检（官方解 0/146 违反 → FEASIBLE；"
         "人为破坏后 48/146 违反 → INFEASIBLE）", "",
         "| 实例 | 原始空间目标 | 非零变量 | 违反行数 | 最大单行违约 | 总违约 | "
         "越界变量 | 判定 |",
         "|---|---|---|---|---|---|---|---|"]

for name in NAMES:
    npy = os.path.join(DIR, "best_%s.npy" % name)
    mps = os.path.join(DIR, name + ".mps")
    if not os.path.exists(npy):
        print(f"[{name}] no best_*.npy, skip")
        continue
    inst = core.Instance(name, mps)
    x = np.load(npy)
    if x.size != inst.n:
        print(f"[{name}] dim mismatch {x.size} != {inst.n}, skip")
        continue
    vals = inst.to_raw(x)
    obj_raw = inst.raw_objective(vals)
    sol_path = os.path.join(DIR, name + ".sol")
    with open(sol_path, "w", encoding="utf-8") as f:
        f.write("=obj= %.10f\n" % obj_raw)
        for k, v in vals.items():
            f.write("%s %.10g\n" % (k, v))
    r = subprocess.run([PY, os.path.join(HERE, "verify_sol.py"), mps, sol_path],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    import re as _re
    def _grab(pat, default="?"):
        m = _re.search(pat, out)
        return m.group(1).strip() if m else default
    nbad = _grab(r"违反行数:\s*([^/\n]+)")
    mviol = _grab(r"最大单行违约:\s*([0-9.eE+-]+)")
    totv = _grab(r"总违约:\s*([0-9.eE+-]+)")
    nbnd = _grab(r"越界变量数:\s*(\d+)")
    lines.append(f"| {name} | {obj_raw:.10g} | {len(vals)} | {nbad} | "
                 f"{mviol} | 总违约 {totv} | 越界 {nbnd} | "
                 f"{'严格可行' if r.returncode == 0 else '不可行'} |")
    print(f"[{name}] obj={obj_raw:.10g} nbad={nbad} viol={totv} exit={r.returncode}")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("report:", REPORT)
