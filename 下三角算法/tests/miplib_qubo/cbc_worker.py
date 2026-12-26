# -*- coding: utf-8 -*-
"""
CBC 参照独立子进程：python cbc_worker.py <实例名> <目录> <mv> <seed>
输出一行 JSON：{"obj": ..., "status": ..., "t": ...}
CBC 原生段错误只会杀死本子进程，不影响主 worker。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import miplib_sa_test as core            # noqa: E402
from verify_simplex_small import extract_sub  # noqa: E402
from verify_hubo import row_views        # noqa: E402


def _emit(obj):
    """带唯一前缀输出，避免被 miplib_sa_test 退出时补打的 Orbit 行干扰"""
    sys.stdout.write("__CBCREF__ " + json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    name, d, mv, sd = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    inst = core.Instance(name, os.path.join(d, name + ".mps"))
    sub = extract_sub(inst, max_vars=mv, seed=sd)
    if sub is None:
        _emit(dict(obj=None, status="sub_none", t=0))
        return
    views = row_views(sub)
    import mip
    mdl = mip.Model()
    mdl.verbose = 0
    mdl.preprocess = 0
    xs = [mdl.add_var(var_type=mip.BINARY) for _ in range(sub.n)]
    for cols, vals, (lb, ub) in views:
        if cols is None:
            continue
        expr = mip.xsum(vals[j] * xs[int(cols[j])] for j in range(cols.size))
        if np.isfinite(lb) and np.isfinite(ub) and abs(ub - lb) < 1e-12:
            mdl += expr == lb
        else:
            if np.isfinite(lb):
                mdl += expr >= lb
            if np.isfinite(ub):
                mdl += expr <= ub
    mdl.objective = mip.xsum(float(sub.c[i]) * xs[i] for i in range(sub.n)) \
        + sub.obj_const
    max_seconds = 60
    st = mdl.optimize(max_seconds=max_seconds)
    obj = float(mdl.objective_value) if st in (
        mip.OptimizationStatus.OPTIMAL,
        mip.OptimizationStatus.FEASIBLE) else None
    _emit(dict(obj=obj, status=str(st), t=max_seconds))


if __name__ == "__main__":
    main()
