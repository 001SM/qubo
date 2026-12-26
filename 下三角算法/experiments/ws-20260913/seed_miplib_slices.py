# -*- coding: utf-8 -*-
"""
把 MIPLIB HUBO 剩余任务切成 7 个互不重叠的 worker 分片，并为每个分片
预置「已完成行」与「CBC 参照缓存」，使每个新 worker 都能正确断点续跑、
且不会重复别人未完成的任务。

分片原则：worker 的未完成集合 = (sizes × subseeds) 矩形 ∩ 未完成。
  已做 subseed 1,2 的走 classic_rows.jsonl（原 main）
  已做 subseed 3,4 的走 classic_rows_c.jsonl（原 tag c）
两份任务的实例集完全相同，只有 subseed 不同，所以矩形天然互不重叠。
"""
import json
import os
import shutil

DIR = r"D:\玻色\下三角算法\tests\miplib_qubo"
INST = "sorrell7,f2000,circ10-3,d20200,ex1010-pi"

# (新tag, subseeds, sizes, 源行文件)
PLAN = [
    ("m1", (1, 2), (20, 40, 50), ["classic_rows.jsonl"]),
    ("m2", (1, 2), (30, 60, 80), ["classic_rows.jsonl"]),
    ("c1", (3, 4), (20, 30), ["classic_rows_c.jsonl"]),
    ("c2", (3, 4), (40,), ["classic_rows_c.jsonl"]),
    ("c3", (3, 4), (50,), ["classic_rows_c.jsonl"]),
    ("c4", (3, 4), (60,), ["classic_rows_c.jsonl"]),
    ("c5", (3, 4), (80,), ["classic_rows_c.jsonl"]),
]

# CBC 缓存取两份的并集（key = name|mvN|sdN，多余键无害）
cbc_union = {}
for fn in ("classic_cbc.json", "classic_cbc_c.json"):
    p = os.path.join(DIR, fn)
    if os.path.exists(p):
        cbc_union.update(json.load(open(p, encoding="utf-8")))

total_seed = 0
for tag, subs, sizes, srcs in PLAN:
    rows_out = os.path.join(DIR, "classic_rows_%s.jsonl" % tag)
    rows = []
    seen = set()
    for fn in srcs:
        p = os.path.join(DIR, fn)
        if not os.path.exists(p):
            continue
        for ln in open(p, encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if r.get("sub_seed") in subs and r.get("mv") in sizes:
                if r["key"] in seen:
                    continue
                seen.add(r["key"])
                rows.append(r)
    with open(rows_out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cbc_out = os.path.join(DIR, "classic_cbc_%s.json" % tag)
    with open(cbc_out, "w", encoding="utf-8") as f:
        json.dump(cbc_union, f, ensure_ascii=False, indent=1)
    # 清掉旧的进度日志，避免与历史混淆
    logp = os.path.join(DIR, "classic_progress_%s.log" % tag)
    if os.path.exists(logp):
        os.remove(logp)
    total_seed += len(rows)
    print("tag=%-3s subseeds=%s sizes=%-10s 预置已完成=%3d 行文件=%s"
          % (tag, subs, ",".join(map(str, sizes)), len(rows),
             os.path.basename(rows_out)))

print("\n预置行合计 =", total_seed)
# 校验：预置总数 + 原两份已完成应一致
n_main = sum(1 for _ in open(os.path.join(DIR, "classic_rows.jsonl"), encoding="utf-8"))
n_c = sum(1 for _ in open(os.path.join(DIR, "classic_rows_c.jsonl"), encoding="utf-8"))
print("原 main=%d c=%d 合计=%d" % (n_main, n_c, n_main + n_c))
