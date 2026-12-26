# -*- coding: utf-8 -*-
"""每侧 e_K 项数分布统计（DP 计数），用于选择 per-side term cap。"""
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
import miplib_sa_test as core          # noqa: E402
from hybrid_build import _canon_side  # noqa: E402


def count_monomials(w, K, cap=5_000_000):
    K = int(K)
    if K <= 0:
        return 0
    dp = [0] * (K + 1)
    dp[0] = 1
    for wj in w.tolist():
        wj = int(wj)
        ndp = [0] * (K + 1)
        pref = 0
        for k in range(K + 1):
            pref += dp[k]
            lo = k - wj - 1
            if lo >= 0:
                pref -= dp[lo]
            ndp[k] = pref if pref <= cap else cap + 1
        dp = ndp
        if min(dp) > cap:
            return None
    c = dp[K]
    return None if c > cap else c


def side_counts(name, d):
    inst = core.Instance(name, os.path.join(d, name + ".mps"))
    order = np.lexsort((inst.ci, inst.ri))
    ri_, ci_, av_ = inst.ri[order], inst.ci[order], inst.av_orig[order]
    sc = inst.scale
    lb_, ub_ = inst.lb * sc, inst.ub * sc
    rs = np.searchsorted(ri_, np.arange(inst.m))
    re_ = np.searchsorted(ri_, np.arange(inst.m), side="right")
    cnts = []
    for r in range(inst.m):
        s, e = rs[r], re_[r]
        if e <= s:
            continue
        vals = av_[s:e]
        negsum = float(-vals[vals < -1e-9].sum())
        for typ, b in (("le", ub_[r] + negsum), ("ge", lb_[r] + negsum)):
            if not np.isfinite(b):
                continue
            cr = _canon_side(vals, b, is_le=(typ == "le"), use_gcd=True)
            if cr:
                w, sgn, K = cr
                c = count_monomials(w, K)
                if c is not None:
                    cnts.append(c)
    return np.array(cnts)


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    for name, d in (("circ10-3", r"D:\玻色\下三角算法\tests\miplib_qubo"),
                    ("sorrell7", r"D:\玻色\下三角算法\tests\miplib_qubo"),
                    ("f2000", r"D:\玻色\下三角算法\tests\miplib_run2")):
        cnts = side_counts(name, d)
        if not len(cnts):
            print(name, "无 strict 侧")
            continue
        p50, p90, p99 = np.percentile(cnts, [50, 90, 99]).astype(int)
        print("%-10s sides=%-6d p50=%-8d p90=%-8d p99=%-8d max=%-9d "
              ">100K:%-5d >10K:%-6d sum=%.3g"
              % (name, len(cnts), p50, p90, p99, cnts.max(),
                 int((cnts > 100000).sum()), int((cnts > 10000).sum()),
                 cnts.sum()))
