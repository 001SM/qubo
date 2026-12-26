import json, glob, collections
rows = []
for f in glob.glob(r"D:\玻色\下三角算法\tests\qaplib\qap_rows*.jsonl"):
    for line in open(f, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
print("TOTAL rows:", len(rows))
print("keys:", sorted(rows[0].keys()))
feas = [r for r in rows if r.get("feas")]
print("feasible rows:", len(feas))
m = collections.defaultdict(lambda: [0, 0])
for r in rows:
    m[r["solver"]][0] += 1
    if r.get("feas"):
        m[r["solver"]][1] += 1
print("-- feasibility by solver --")
for k, v in sorted(m.items()):
    print("  %s: feas %d/%d" % (k, v[1], v[0]))
insts = sorted(set(r["name"] for r in rows))
print("instances(%d):" % len(insts), insts)
print("-- per instance --")
print("  %-10s %5s %5s %8s %8s %10s %10s" % ("inst", "rows", "feas", "n", "lambda", "bestgap%", "bestgapE%"))
for inst in insts:
    rs = [r for r in rows if r["name"] == inst]
    ok = [r for r in rs if r.get("feas")]
    bg = min([r["gap"] for r in ok]) if ok else None
    be = min([r["gapE"] for r in rs])
    print("  %-10s %5d %5d %8d %8.1f %10s %10.2f" % (
        inst, len(rs), len(ok), rs[0]["n"], rs[0]["lam"],
        ("%.4f" % bg) if bg is not None else "-", be))
print("-- rows with feas=True --")
for r in rows:
    if r.get("feas"):
        print("   %-10s %-5s s%-4d gap=%.4f%% gapE=%.2f%%" % (r["name"], r["solver"], r["seed"], r["gap"], r["gapE"]))
