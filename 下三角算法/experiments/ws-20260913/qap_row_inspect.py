# -*- coding: utf-8 -*-
"""看 QAP 实验记录里 nug20/had20 各求解器的 重启/翻转 数，判断是否被预算截断。"""
import json, glob

for f in glob.glob(r"D:\玻色\下三角算法\tests\qaplib\qap_rows*.jsonl"):
    for ln in open(f, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        if r.get("name") in ("nug20", "had20", "nug12") and "err" not in r:
            print("%-9s %-6s s%-4d feas=%-5s flip=%-9d restart=%-6d t=%.0f E=%.6g"
                  % (r["name"], r["solver"], r["seed"], r["feas"],
                     r["n_flip"], r["n_restart"], r["t"], r["E"]))
