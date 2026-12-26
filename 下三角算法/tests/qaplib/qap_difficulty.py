# -*- coding: utf-8 -*-
# perm 族逐实例命中率 × 难度特征（n、流量优势度、稀疏度、λ/OPT）
import json, glob, sys, collections
import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")
from qap_hubo import parse_dat, QAP_DIR
import os

rows = {}
for f in glob.glob(r"D:\玻色\下三角算法\tests\qaplib\qap_rows*.jsonl"):
    for ln in open(f, encoding="utf-8"):
        ln = ln.strip()
        if ln:
            r = json.loads(ln)
            rows[r["key"]] = r

per = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])  # total, hit, gap_sum, worst
lamopt = {}
for r in rows.values():
    if not r["mode"].startswith("perm"):
        continue
    nm = r["name"]
    hit = r["feas"] and abs(r["gap"]) < 1e-6
    per[nm][0] += 1
    if hit:
        per[nm][1] += 1
    per[nm][2] += r["gap"]
    per[nm][3] = max(per[nm][3], r["gap"])
    lamopt[nm] = (r["lam"], r["opt"], r["n"])

print("%-9s %-3s %-6s %-7s %-7s %-8s %-7s %-6s %-8s" %
      ("实例", "n", "命中", "平均gap", "最差gap", "流量优势", "非零率A", "非零率B", "λ/OPT"))
recs = []
for nm, (tot, hit, gs, worst) in per.items():
    n, A, B = parse_dat(os.path.join(QAP_DIR, nm + ".dat"))
    fd = float(A.std() / max(A.mean(), 1e-12))          # flow dominance
    densa = float((A > 0).mean())
    densb = float((B > 0).mean())
    lam, opt, _ = lamopt[nm]
    recs.append((hit / tot, nm, n, hit, tot, gs / tot, worst, fd, densa, densb, lam / opt))
for hr, nm, n, hit, tot, avg, worst, fd, da, db, lo in sorted(recs):
    print("%-9s %-3d %d/%-4d %-7.3f %-7.3f %-8.2f %-7.2f %-6.2f %-8.1f" %
          (nm, n, hit, tot, avg, worst, fd, da, db, lo))

# 相关性：命中率 vs 各特征
import statistics
xs = {k: [] for k in ("n", "fd", "da", "db", "lo")}
ys = []
for hr, nm, n, hit, tot, avg, worst, fd, da, db, lo in recs:
    ys.append(hr)
    for k, v in (("n", n), ("fd", fd), ("da", da), ("db", db), ("lo", lo)):
        xs[k].append(v)
def corr(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else 0.0
print()
print("=== 命中率与各特征的 Pearson 相关 ===")
for k in xs:
    print("  %-8s r = %+.3f" % (k, corr(xs[k], ys)))
