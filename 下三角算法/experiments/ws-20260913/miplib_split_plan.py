# -*- coding: utf-8 -*-
"""统计 MIPLIB HUBO 实验按 (tag, mv) 的完成量，用于切分并行 worker。"""
import json, os, glob, collections

DIR = r"D:\玻色\下三角算法\tests\miplib_qubo"
TAGS = {"main": "classic_rows.jsonl", "b": "classic_rows_b.jsonl", "c": "classic_rows_c.jsonl"}
TAG_SUBSEEDS = {"main": (1, 2), "b": (1, 2), "c": (3, 4)}
N_INST = {"main": 5, "c": 5, "b": 3}

print("%-6s %-4s %6s %6s %6s" % ("tag", "mv", "done", "total", "remain"))
plan = {}
for tag, fn in TAGS.items():
    p = os.path.join(DIR, fn)
    if not os.path.exists(p):
        continue
    cnt = collections.Counter()
    for ln in open(p, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        cnt[r["mv"]] += 1
    for mv in (20, 30, 40, 50, 60, 80):
        tot = N_INST[tag] * 2 * 4 * 2
        d = cnt.get(mv, 0)
        print("%-6s %-4d %6d %6d %6d" % (tag, mv, d, tot, tot - d))
        plan[(tag, mv)] = tot - d
print()
print("总剩余任务 =", sum(plan.values()))
print("总剩余核心小时 = %.1f" % (sum(plan.values()) * 1200 / 3600))
