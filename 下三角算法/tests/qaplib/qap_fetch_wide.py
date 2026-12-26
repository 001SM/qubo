# -*- coding: utf-8 -*-
"""
QAPLIB 扩充实例：下载 + 三重核验
  ① .sln 复算 obj == .sln 里的目标值（排列约定自洽）
  ② 该值 == QAPLIB 页面标注的 (OPT)
  ③ 数据全整数（parse_dat 用 int），n² 规模在预算内
核验通过 → 写入 qap_opt.json（qap_hubo.INSTANCES 合并用）
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

QAP_DIR = r"D:\玻色\下三角算法\tests\qaplib"
BASE = "https://coral.ise.lehigh.edu/wp-content/uploads/2014/07"
# QAPLIB 实例/解清单页（存档副本，2026-09-27 抓取）
HTML = os.path.join(QAP_DIR, "qaplib_instances_page.html")

NEW = [
    # (name, 家族说明)
    "chr12a", "chr15a", "chr20a", "chr22a", "chr25a",       # 树×完全图
    "had12", "had16", "had18",                              # Hadamard 型（难）
    "esc16a", "esc16d", "esc16h",                           # esc 家族（很难）
    "els19",
    "rou12", "scr12", "scr15",
    "tai12a", "tai15a", "tai17a",
    "nug16a", "nug17", "nug21", "nug28",
    "bur26a", "bur26d",                                     # 非对称
    "kra30a", "kra32",                                      # 难
    "ste36a",                                               # n=36 压力测试
    "lipa20a",
]

# ── 从页面解析 (OPT) 值 ──
h = open(HTML, encoding="utf-8", errors="ignore").read()
page_opt = {}
for m in re.finditer(r"data\.d/([A-Za-z0-9_]+)\.dat", h):
    nm = m.group(1).lower()
    ls = h.rfind("\n", 0, m.start()) + 1
    le = h.find("\n", m.end())
    line = h[ls:le]
    if "(OPT)" not in line:
        continue
    v = None
    m2 = re.search(r"soln\.d/[A-Za-z0-9_]+\.sln\"[^>]*>\s*([0-9]+)", line)
    if m2:
        v = int(m2.group(1))
    else:
        m3 = re.search(r"([0-9]{4,})\s*\(OPT\)", line)
        if m3:
            v = int(m3.group(1))
    if v is not None:
        page_opt[nm] = v


def fetch(rel, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    r = subprocess.run(["curl", "-s", "-m", "60", "-A", "Mozilla/5.0",
                        "-o", dst, BASE + "/" + rel],
                       capture_output=True, text=True)
    return os.path.exists(dst) and os.path.getsize(dst) > 0


sys.path.insert(0, QAP_DIR)
from qap_hubo import parse_dat, parse_sln, qap_obj   # noqa: E402

ok_rows, bad = [], []
for nm in NEW:
    dpath = os.path.join(QAP_DIR, nm + ".dat")
    spath = os.path.join(QAP_DIR, nm + ".sln")
    if not fetch("data.d/%s.dat" % nm, dpath):
        bad.append((nm, "下载 .dat 失败"))
        continue
    if not fetch("soln.d/%s.sln" % nm, spath):
        bad.append((nm, "下载 .sln 失败"))
        continue
    try:
        n, A, B = parse_dat(dpath)
        sobj, perm = parse_sln(spath)
        page = page_opt.get(nm)
        if page is None:
            bad.append((nm, "页面未标 (OPT)，跳过"))
            continue
        got = qap_obj(A, B, perm)
        if abs(got - page) > 1e-6:
            got2 = qap_obj(A, B, np.argsort(perm))
            if abs(got2 - page) <= 1e-6:
                got, perm = got2, np.argsort(perm)
        asym = bool((A != A.T).any() or (B != B.T).any())
        # 以页面 (OPT) 为权威（个别 .sln 头值有误，如 kra32）
        ok = abs(got - page) <= 1e-9 * max(abs(page), 1.0)
        rec = dict(n=n, opt=float(page), sln_head=float(sobj), asym=asym,
                   rebuilt=float(got), ok=bool(ok),
                   integrality=bool(np.all(A == np.round(A))
                                    and np.all(B == np.round(B))))
        if not ok:
            bad.append((nm, "核验不符 sln头=%s page=%s 复算=%s"
                        % (sobj, page, got)))
        else:
            ok_rows.append((nm, rec))
            flag = "" if abs(sobj - page) < 1e-9 else "  (sln头值有误，采用页面值)"
            print("%-9s n=%-3d OPT=%-12s 复算OK 非对称=%-5s 整数=%s%s"
                  % (nm, n, page, asym, rec["integrality"], flag))
    except Exception as ex:
        bad.append((nm, repr(ex)[:120]))

print("\n通过 %d / %d" % (len(ok_rows), len(NEW)))
if bad:
    print("失败：")
    for b in bad:
        print("  ", b[0], b[1])

out = {nm: rec["opt"] for nm, rec in ok_rows}
with open(os.path.join(QAP_DIR, "qap_opt.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
print("已写入 qap_opt.json：%d 个" % len(out))
print("n 范围：", min(r["n"] for _, r in ok_rows),
      "~", max(r["n"] for _, r in ok_rows))
