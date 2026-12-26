# -*- coding: utf-8 -*-
"""
QUBO 路线诊断（只读分析，不改动算法逻辑）
==========================================
目的：定位 ramos3 可行但目标差 10 倍 / supportcase30 不可行的根因。

统计三类事实：
  A. 尺度对比：原目标系数 |c| vs 罚项系数 lam、|Q| 的量级
  B. 温度匹配：固定温度 T_start=5.0 / T_end=0.001 相对于 QUBO 能量尺度
  C. 解质量：从 SA 解出发做"保持可行"的贪心单翻转，看目标还能降多少
     （若能大幅下降 -> 说明 SA 根本没在优化原目标）

用法：
  python diag_scale.py ramos3,supportcase30            # 仅 A/B 静态统计
  python diag_scale.py ramos3,supportcase30 60         # A/B + C（重跑 SA 60s）
结果同时写入 diag_out.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import miplib_sa_test as core  # noqa: E402
from qubo_build import build_qubo  # noqa: E402

DIR = r"D:\玻色\下三角算法\tests\miplib_qubo"
T_START, T_END = 5.0, 0.001          # sa_iterative_v1.SA_T_START / SA_T_END

_LOGF = None


def out(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode(), flush=True)
    if _LOGF:
        _LOGF.write(msg + "\n")
        _LOGF.flush()


def qs(a, ps=(50, 90, 99, 100)):
    a = np.abs(np.asarray(a, dtype=float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return "empty"
    res = []
    for x in ps:
        tag = "max" if x == 100 else "p%d" % x
        res.append("%s=%.4g" % (tag, np.percentile(a, x)))
    return "  ".join(res)


def row_lambda_stats(inst, cmax, lam_scale=1.0, cap=1e4):
    """复算 build_qubo 里的逐行罚权 lam_r 分布"""
    ri, ci, av = inst.ri_r, inst.ci_r, inst.av_r
    rs = np.searchsorted(ri, np.arange(inst.m))
    re_ = np.searchsorted(ri, np.arange(inst.m), side="right")
    lams, vus = [], []
    for r in range(inst.m):
        s, e = rs[r], re_[r]
        if e <= s:
            continue
        vals = av[s:e]
        vu = min(float(np.abs(vals).min()), 1.0)
        vus.append(vu)
        lams.append(min(lam_scale * 2.0 * cmax / max(vu ** 2, 1e-18), cap * cmax))
    return np.array(lams), np.array(vus)


def greedy_flip(inst, x, Adense, max_iter=500, log=out):
    """可行性邻域内的贪心单翻转（只接受仍严格可行且降目标的翻转）"""
    x = np.asarray(x).copy().astype(np.int8)
    lo = inst.lb[:, None]
    hi = inst.ub[:, None]
    lhs = inst.lhs_init(x)
    obj0 = float(inst.c @ x)
    moves = 0
    for _ in range(max_iter):
        sgn = (1 - 2 * x).astype(np.float64)
        lhs_new = lhs[:, None] + Adense * sgn[None, :]
        viol = np.maximum(0.0, lo - lhs_new) + np.maximum(0.0, lhs_new - hi)
        ok = viol.max(axis=0) <= inst.tol
        dobj = inst.c * sgn
        ok &= (dobj < -1e-9)
        if not ok.any():
            break
        cand = np.where(ok)[0]
        j = int(cand[np.argmin(dobj[cand])])
        x[j] ^= 1
        lhs = inst.lhs_init(x)
        moves += 1
    return x, float(inst.c @ x), moves


def main():
    global _LOGF
    names = [s for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else
                         ["ramos3", "supportcase30"]) if s.strip()]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    _LOGF = open(os.path.join(DIR, "diag_out.txt"), "a", encoding="utf-8")
    out("\n" + "#" * 78)
    out("# 诊断开始 %s  budget=%s" % (__import__("time").strftime("%H:%M:%S"), budget))

    for name in names:
        inst = core.Instance(name, os.path.join(DIR, name + ".mps"))
        qb = build_qubo(inst, slack="binary")
        h, Q, n_orig = qb["h"], qb["Q"], qb["n_orig"]
        c = np.asarray(inst.c, dtype=float)
        cmax = max(1.0, float(inst.cmax))
        lams, vus = row_lambda_stats(inst, cmax)
        cnz = np.abs(c[c != 0])

        out("=" * 78)
        out("[%s] n_orig=%d  m=%d  slack=%d  total=%d  nnz=%d  minimize=%s"
            % (name, n_orig, inst.m, qb["n_slack"], qb["n_total"], qb["nnz"],
               getattr(inst, "minimize", "?")))
        out("  A1 原目标系数 cmax=%.4g   非零 %d/%d"
            % (cmax, int((c != 0).sum()), c.size))
        out("     |c| 非零     : %s" % qs(cnz))
        out("  A2 逐行罚权 lam_r : %s" % qs(lams))
        out("     行最小系数 vu_r: %s" % qs(vus))
        out("  A3 罚项对角 |h[n:]|: %s" % qs(h[n_orig:]))
        out("  A4 耦合 |Q|        : %s" % qs(Q.data))
        out("  A5 全量 |h|        : %s" % qs(h))
        med_lam = float(np.median(np.abs(lams)))
        med_c = float(np.median(cnz)) if cnz.size else 1.0
        out("  A6 罚权中位/原目标中位 = %.4g   (>1e2 即原目标被淹没)" % (med_lam / med_c))
        out("  B1 固定温度 T_start=%.4g  T_end=%.4g" % (T_START, T_END))
        out("     T_start/罚权中位 = %.4g" % (T_START / max(1e-30, med_lam)))
        out("     T_start/|c|中位   = %.4g" % (T_START / max(1e-30, med_c)))
        out("     T_end  /|c|中位   = %.4g" % (T_END / max(1e-30, med_c)))

        if budget > 0:
            from scipy.sparse import coo_matrix
            from run_qubo_sa import solve_qubo
            A = coo_matrix((inst.av, (inst.ri, inst.ci)),
                           shape=(inst.m, inst.n)).tocsr()
            Adense = A.toarray()
            bits, energy, const_term, rnd, wall = solve_qubo(
                h, Q, budget_s=budget, seed=42, max_rounds=6,
                steps_cap=150000, boost_alpha=1.0, log=out)
            x = bits[:n_orig].astype(np.int8)
            lhs = inst.lhs_init(x)
            vv = inst.viol(lhs)
            nbad = int((vv > inst.tol).sum())
            obj = float(c @ x) + float(inst.obj_const)
            out("  C1 SA 解：目标=%.8g  违反行=%d/%d  违约和=%.4g  耗时=%.0fs  轮=%d"
                % (obj, nbad, inst.m, float(vv.sum()), wall, rnd))
            x2, obj2, mv = greedy_flip(inst, x, Adense)
            vv2 = inst.viol(inst.lhs_init(x2))
            nbad2 = int((vv2 > inst.tol).sum())
            out("  C2 可行性内贪心单翻转：%d 步 -> 目标=%.8g  违反行=%d  改善=%.6g"
                % (mv, obj2 + float(inst.obj_const), nbad2, obj - obj2))
            if nbad == 0 and mv > 0:
                out("  C3 结论：SA 解离原目标局部最优还差 %.4g（SA 没在优化目标）"
                    % (obj - obj2))
            elif nbad == 0:
                out("  C3 结论：SA 解已是可行性邻域内的原目标局部最优")
            else:
                out("  C3 结论：SA 解不可行，无法做目标局部搜索")

    out("# 诊断结束")
    _LOGF.close()


if __name__ == "__main__":
    main()
