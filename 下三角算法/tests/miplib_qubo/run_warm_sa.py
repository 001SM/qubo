# -*- coding: utf-8 -*-
"""
CBC / LP 热启动实验（混合编码 QUBO × 迭代消元 SA）
==================================================
路线：
  MPS ──┬─→ LP 松弛（HiGHS）→ LP 界 + 取整解 x_lp
        ├─→ CBC 限时（python-mip）→ 可行整数解 x_cbc
        ├─→ 官方已知解 .sol（若有）→ x_sol
        └─→ 混合编码 QUBO（strict e_K + 松弛兜底）
  把 x_* 嵌入 QUBO 空间（原变量照抄 / 松弛变量按"恰好消违"赋值 /
  Rosenberg 辅助变量取 AND / 自由变量贪心压罚）得到热启动向量 x0，
  再用迭代消元 SA 求解（每轮前 warm_rounds 次 SA 以 x0 为初值），
  与冷启动（x0=None）同预算同种子对比。

用法：
  python run_warm_sa.py --cbc 90 --budget 180 --sources cold,lp,cbc,sol
结果：warm_results.md（覆盖写）+ warm_run.log（追加）
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np
from scipy import sparse as sp

sys.path.insert(0, r"D:\玻色\合并退火")
sys.path.insert(0, r"D:\玻色\合并退火\qaoa_versions")
sys.path.insert(0, r"D:\玻色\合并退火\sa_versions")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 注意：不要包装 sys.stdout —— run_qubo_sa 导入时已包装（双重包装会 I/O closed）。

import miplib_sa_test as core                    # noqa: E402
from hybrid_build import build_hybrid_qubo       # noqa: E402
from run_qubo_sa import solve_qubo               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = {
    "sorrell7":  HERE,
    "ramos3":    HERE,
    "circ10-3":  HERE,
    "f2000":     r"D:\玻色\下三角算法\tests\miplib_run2",
    "d20200":    r"D:\玻色\下三角算法\tests\miplib_run2",
    "t1722":     r"D:\玻色\下三角算法\tests\miplib_run2",
    "ex1010-pi": r"D:\玻色\下三角算法\tests\miplib_run2",
}
# 小实例在前，便于尽早看到增量结果
ORDER = ["sorrell7", "f2000", "d20200", "ramos3", "circ10-3", "ex1010-pi", "t1722"]


# ══════════════════════════════════════════════════════════════
# LP / CBC（自带 fd 级日志抑制，避免 CBC/Clp 的 C 层输出污染控制台）
# ══════════════════════════════════════════════════════════════

@contextlib.contextmanager
def redirect_fd1(path):
    """把 C 层 stdout（文件描述符 1）临时重定向到文件，压住 CBC/Clp 原生日志。"""
    try:
        sys.stdout.flush()
    except Exception:
        pass
    saved = os.dup(1)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(fd, 1)
    try:
        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os.dup2(saved, 1)
        os.close(fd)
        os.close(saved)


def lp_solve_frac(inst):
    """LP 松弛（HiGHS）→ (lp_obj, 分数解 x)。与 core.lp_relax 同一建模，但返回分数解。"""
    from scipy.optimize import linprog
    n, m = inst.n, inst.m
    A = sp.csc_matrix((inst.av_r, (inst.ri_r, inst.ci_r)), shape=(m, n))
    nL = np.isfinite(inst.ub) & ~np.isfinite(inst.lb)
    nG = ~np.isfinite(inst.ub) & np.isfinite(inst.lb)
    nE = np.isfinite(inst.ub) & np.isfinite(inst.lb) & (inst.ub == inst.lb)
    nR = np.isfinite(inst.ub) & np.isfinite(inst.lb) & (inst.ub != inst.lb)
    A_ub = sp.vstack([A[nL], -A[nG], A[nR], -A[nR]]).tocsc() \
        if (nL.sum() + nG.sum() + nR.sum()) else None
    b_ub = np.concatenate([inst.ub[nL], -inst.lb[nG], inst.ub[nR],
                           -inst.lb[nR]]) if A_ub is not None else None
    A_eq = A[nE].tocsc() if nE.any() else None
    b_eq = inst.ub[nE] if nE.any() else None
    res = linprog(inst.c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, 1)] * n, method="highs")
    if not res.success:
        return None, None
    return float(res.fun), np.asarray(res.x)


def lp_round_candidates(xf, tol=1e-6):
    """分数 LP 解的三种取整：向下 / 就近 / 向上。返回 {标签: 0/1 向量}。"""
    cand = {}
    cand["lp-floor"] = (xf >= 1.0 - tol).astype(np.int8)
    cand["lp-nearest"] = (xf >= 0.5).astype(np.int8)
    cand["lp-ceil"] = (xf > tol).astype(np.int8)
    return cand


def cbc_solve(name, d, secs, logdir):
    """CBC 限时求解（关闭预处理、偏重可行性），返回 (status, obj, 稀疏解 dict)。

    关闭 presolve 是为了把有限的时间预算全部用于搜索 incumbent，
    否则像 sorrell7 这类实例预处理就会吃光时限。
    """
    path = os.path.join(r"D:\miplib_ascii", name + ".mps")
    if not os.path.exists(path):
        path = os.path.join(d, name + ".mps")
    os.makedirs(logdir, exist_ok=True)
    lg = os.path.join(logdir, "%s.log" % name)
    try:
        import mip
    except Exception as e:
        return "no-mip: %s" % e, None, None
    try:
        with redirect_fd1(lg):
            mdl = mip.Model()
            mdl.verbose = 0
            mdl.read(path)
            mdl.verbose = 0
            mdl.preprocess = 0
            try:
                mdl.emphasis = mip.SearchEmphasis.FEASIBILITY
            except Exception:
                pass
            mdl.max_seconds = secs
            st = mdl.optimize(max_seconds=secs)
        if mdl.num_solutions:
            sol = {}
            for v in mdl.vars:
                if v.x > 0.5:
                    sol[v.name] = v.x
            return str(st), float(mdl.objective_value), sol
        return str(st), None, None
    except Exception as e:
        return "error: %s" % str(e)[:80], None, None


# ══════════════════════════════════════════════════════════════
# 解 → QUBO 空间热启动向量
# ══════════════════════════════════════════════════════════════

def qubo_energy(bits, h, Q):
    return float(bits @ (Q @ bits) + h @ bits)


def _greedy_weights(weights, target):
    """降序贪心把 target 表示为 weights 子集和（binary 权重 1,2,4,..,rem 时可精确）。"""
    sel, rem = [], float(target)
    for k in np.argsort(-weights):
        w = float(weights[k])
        if w <= rem + 1e-9:
            sel.append(int(k))
            rem -= w
    return sel


def qubo_bits_from_x(q, x_orig):
    """原始变量解 → QUBO 空间 0/1 向量。

    原变量段照抄；兜底侧的松弛变量按"恰好抵消该行罚项"赋值（该行被满足时
    罚项可精确归零，被违反时给最接近的取值）；Rosenberg 辅助变量取
    lit(n1)·lit(n2)（gadget 在该取值下代价为 0）。
    """
    n_total, n_orig = q["n_total"], q["n_orig"]
    bits = np.zeros(n_total, dtype=np.int8)
    x = np.asarray(x_orig, dtype=np.int8).reshape(-1)
    k = min(x.size, n_orig)
    bits[:k] = x[:k]

    for _lam_r, ids, a, d in q["slack_rows"]:
        is_sl = ids >= n_orig
        if not is_sl.any():
            continue
        p = float(np.dot(a[~is_sl], bits[ids[~is_sl]])) + float(d)
        a_sl = a[is_sl]
        sgn = 1.0 if a_sl[0] > 0 else -1.0
        target = -p / sgn                        # 需要的松弛量（≥0 才有意义）
        if target <= 1e-9:
            continue
        wabs = np.abs(a_sl)
        target = min(target, float(wabs.sum()))
        sl_ids = ids[is_sl]
        for kk in _greedy_weights(wabs, target):
            bits[sl_ids[kk]] = 1

    n_base = q["n_base"]
    for kk in sorted(q["aux_defs"]):
        n1, n2 = q["aux_defs"][kk]
        v1 = bits[n1[0]] if n1[1] > 0 else 1 - bits[n1[0]]
        v2 = bits[n2[0]] if n2[1] > 0 else 1 - bits[n2[0]]
        bits[n_base + kk] = 1 if (v1 and v2) else 0
    return bits


def cleanup_free_ids(bits, h, Q, free_ids, max_flips=3000, tol=1e-9):
    free = np.asarray(free_ids, dtype=np.int64)
    free = free[free < bits.size]
    if free.size == 0:
        return bits, 0
    Qc = Q.tocsr()
    QT = Qc.T.tocsr()
    flips = 0
    while flips < max_flips:
        s = h + Qc.dot(bits) + QT.dot(bits)
        delta = (1 - 2 * bits.astype(np.int64)) * s
        cand = free[delta[free] < -tol]
        if cand.size == 0:
            break
        i = int(cand[int(np.argmin(delta[cand]))])
        bits[i] = 1 - bits[i]
        flips += 1
    return bits, flips


# ══════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════

def origin_obj(inst, x):
    v = float(inst.c @ x)
    if not inst.minimize:
        v = -v
    return v + inst.obj_const


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="")
    ap.add_argument("--sources", default="cold,lp,cbc,sol")
    ap.add_argument("--cbc", type=int, default=90, help="CBC 限时（秒/实例）")
    ap.add_argument("--budget", type=int, default=180, help="每次 SA 预算（秒）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--steps-cap", type=int, default=150_000)
    ap.add_argument("--warm-frac", type=float, default=1.0,
                    help="每轮用热启动初值的投票比例（1=纯低温精修）")
    ap.add_argument("--warm-flip", type=float, default=0.0,
                    help="热启动初值的随机翻转率（0=直接从热解出发）")
    ap.add_argument("--warm-t-scale", type=float, default=0.05,
                    help="热启动票的温度缩放（越接近 0 越像贪心局部搜索）")
    ap.add_argument("--slack", default="binary", choices=["unary", "binary"])
    ap.add_argument("--cleanup", type=int, default=2000,
                    help="热启动自由变量贪心压缩的最大翻转次数")
    ap.add_argument("--report-only", action="store_true",
                    help="只根据 warm_rows.json 重新生成报告，不跑实验")
    ap.add_argument("--log", default="warm_run.log")
    ap.add_argument("--out", default="warm_results.md")
    a = ap.parse_args()

    srcs = [s.strip() for s in a.sources.split(",") if s.strip()]
    if a.report_only:
        names = []
    else:
        names = ([x.strip() for x in a.instances.split(",") if x.strip()]
                 if a.instances else ORDER)
    LOGF = open(os.path.join(HERE, a.log), "a", encoding="utf-8")

    def plog(msg):
        print(msg, flush=True)
        LOGF.write(msg + "\n")
        LOGF.flush()

    plog(f"\n{'#'*70}\n# 热启动实验开始 {time.strftime('%Y-%m-%d %H:%M:%S')}"
         f"  sources={srcs} cbc={a.cbc}s sa={a.budget}s seed={a.seed}")

    rows = []
    diag = {}
    ROW_STORE = os.path.join(HERE, "warm_rows.json")
    SRC_ORDER = ["cold", "warm-lp", "warm-cbc", "warm-sol"]
    try:
        with open(ROW_STORE, encoding="utf-8") as f:
            saved_rows = json.load(f)
    except Exception:
        saved_rows = []

    def fm(v, nd=6):
        return "-" if v is None else f"{v:.{nd}g}"

    def _jsonable(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return str(o)

    def write_report():
        """本次 + 历史（warm_rows.json）结果合并写盘；每个实例跑完即刷新，
        单实例崩溃也不会丢掉已完成的结果。"""
        merged = {}
        for r in list(saved_rows) + list(rows):
            merged[(r["name"], r["src"])] = r

        def _key(item):
            nm, sc = item          # merged 的键本身就是 (实例, 来源)
            return (ORDER.index(nm) if nm in ORDER else 99,
                    SRC_ORDER.index(sc) if sc in SRC_ORDER else 99)

        lines = ["# CBC / LP 热启动实验结果", "",
                 f"编码：hybrid（strict e_K + {a.slack} 松弛兜底）；SA 预算 "
                 f"{a.budget}s/次；CBC 限时 {a.cbc}s；seed={a.seed}；"
                 f"热启动票比例 {a.warm_frac}、温度缩放 {a.warm_t_scale}、"
                 f"翻转率 {a.warm_flip}；"
                 f"生成时间 {time.strftime('%Y-%m-%d %H:%M')}", "",
                 "| 实例 | 变量 | 行 | QUBO | 耦合 | LP界 | CBC({}s)解 | 已知解 | 来源 | "
                 "起手目标 | 起手违反 | 起手能量 | 结果目标 | 纸面 | gap% | LPgap% | "
                 "违反行 | 翻转 | SA s |".format(a.cbc),
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in sorted(merged, key=_key):
            r = merged[k]
            g = "-" if r["gap"] is None else f"{r['gap']:.3f}"
            lg = "-" if r["lpgap"] is None else f"{r['lpgap']:.3f}"
            lines.append(
                f"| {r['name']} | {r['n']} | {r['m']} | {r['n_total']} | {r['nnz']} | "
                f"{fm(r['lp'])} | {fm(r['cbc'])} | {fm(r['sol'])} | {r['src']} | "
                f"{fm(r['x0_obj'])} | {'-' if r['x0_bad'] is None else r['x0_bad']} | "
                f"{fm(r['x0_e'])} | {fm(r['obj'], 8)} | {r['paper']} | {g} | {lg} | "
                f"{r['nbad']} | {'-' if r['flips'] is None else r['flips']} | "
                f"{r['wall']} |")
        out = os.path.join(HERE, a.out)
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n\n")
        with open(ROW_STORE, "w", encoding="utf-8") as f:
            json.dump(list(merged.values()), f, ensure_ascii=False,
                      indent=1, default=_jsonable)

    for name in names:
        d = DIRS.get(name)
        p = os.path.join(d, name + ".mps") if d else None
        if not d or not os.path.exists(p):
            plog(f"===== {name} ===== 文件缺失，跳过")
            continue
        core.DIR = d
        core.SOL_DIR = os.path.join(d, "solutions")
        solu = core.load_solu()
        plog(f"\n{'='*64}\n===== {name} ===== {time.strftime('%H:%M:%S')}")
        t0 = time.time()
        inst = core.Instance(name, p)
        ref = solu.get(name)
        plog(f"  解析 {inst.parse_s:.0f}s  变量 {inst.n}  行 {inst.m}  "
             f"{'min' if inst.minimize else 'max'}  纸面最优 "
             f"{ref[1] if ref else '-'} ({ref[0] if ref else '-'})")

        # ── 1) LP 松弛（HiGHS）+ 三种取整候选取优 ──
        t_lp = time.time()
        lp_bound, x_lp, lp_label = None, None, "-"
        try:
            lp_val, xf = lp_solve_frac(inst)
            if lp_val is not None:
                lp_bound = lp_val + inst.obj_const
                if not inst.minimize:
                    lp_bound = -lp_bound
                best = None
                for lab, xc in lp_round_candidates(xf).items():
                    vv = inst.viol(inst.lhs_init(xc))
                    nb = int((vv > inst.tol).sum())
                    ob = origin_obj(inst, xc)
                    plog(f"    {lab:11s} 目标={ob:.6g} 违反行={nb}/{inst.m}")
                    if best is None or (nb, ob) < best[0]:
                        best = ((nb, ob), lab, xc)
                if best:
                    _, lp_label, x_lp = best
        except Exception as e:
            plog(f"  LP 失败：{str(e)[:80]}")
        plog(f"  LP(HiGHS) {time.time()-t_lp:.1f}s  界="
             f"{'None' if lp_bound is None else f'{lp_bound:.6g}'}"
             f"  选取 {lp_label}")

        # ── 2) CBC 限时（preprocess=0 + 偏重可行性）──
        t_cbc = time.time()
        x_cbc, cbc_st, cbc_obj = None, "-", None
        if "cbc" in srcs:
            try:
                cbc_st, _raw, cbc_sol = cbc_solve(
                    name, d, a.cbc, os.path.join(HERE, "cbc_logs"))
            except Exception as e:      # CBC 原生层崩溃无法捕获，此处只兜 Python 层
                plog(f"  CBC 异常：{str(e)[:80]}")
                cbc_st, cbc_sol = "error", None
            x_cbc = core.cbc_sol_to_x(inst, cbc_sol) if cbc_sol else None
            if x_cbc is None:
                cache = os.path.join(d, "cbc_%s.npy" % name)
                if os.path.exists(cache):
                    x_cbc = np.load(cache).astype(np.int8)
                    cbc_st += " (缓存解)"
            if x_cbc is not None:
                cbc_obj = origin_obj(inst, x_cbc)
                vv = inst.viol(inst.lhs_init(x_cbc))
                cbc_bad = int((vv > inst.tol).sum())
            else:
                cbc_bad = None
        else:
            cbc_bad = None
        plog(f"  CBC({a.cbc}s) 实际 {time.time()-t_cbc:.0f}s  status={cbc_st}  "
             f"解目标={'-' if cbc_obj is None else f'{cbc_obj:.6g}'}"
             f"  违反行={'-' if cbc_bad is None else f'{cbc_bad}/{inst.m}'}")

        # ── 3) 官方已知解 ──
        x_sol, sol_obj = None, None
        try:
            _o, x_sol = core.load_known_sol(inst)
            if x_sol is not None:
                sol_obj = origin_obj(inst, x_sol)
        except Exception as e:
            plog(f"  已知解读取失败：{str(e)[:60]}")
        plog(f"  官方已知解 {'有' if x_sol is not None else '无'}"
             f"  解目标={'-' if sol_obj is None else f'{sol_obj:.6g}'}")

        # ── 4) 混合编码 ──
        t_b = time.time()
        q = build_hybrid_qubo(inst, mode="strict", slack=a.slack)
        build_s = time.time() - t_b
        free_ids = np.arange(q["n_orig"], q["n_base"])
        free_ids = np.concatenate([free_ids, np.arange(q["n_base"], q["n_total"])])
        plog(f"  编码 {build_s:.0f}s  strict={q['rows_ok']} 兜底={q['rows_fb']} "
             f"跳过={q['rows_skip']}  松弛={q['n_slack']} 辅助={q['n_aux']}  "
             f"QUBO={q['n_total']} 耦合={q['nnz']}")

        # ── 5) 各热启动源 ──
        xsrc = {"lp": x_lp, "cbc": x_cbc, "sol": x_sol}
        x0s = {}
        for s in srcs:
            if s == "cold":
                continue
            xr = xsrc.get(s)
            if xr is None:
                plog(f"  [{s}] 无可用解，跳过")
                continue
            b = qubo_bits_from_x(q, xr)
            b, nf = cleanup_free_ids(b, q["h"], q["Q"], free_ids, a.cleanup)
            xo = b[:q["n_orig"]]
            vv = inst.viol(inst.lhs_init(xo))
            nb = int((vv > inst.tol).sum())
            x0s[s] = b
            plog(f"  [{s}] 热启动向量：QUBO能量={qubo_energy(b, q['h'], q['Q']):.6g}"
                 f"  自由变量压缩{nf}次  原空间目标={origin_obj(inst, xo):.6g}"
                 f"  违反行={nb}/{inst.m}")
            diag.setdefault(name, {})[s] = dict(obj=origin_obj(inst, xo),
                                                nbad=nb, energy=qubo_energy(b, q["h"], q["Q"]))

        # ── 6) SA：冷 + 各热启动 ──
        for s in srcs:
            x0 = x0s.get(s)
            if s != "cold" and x0 is None:
                continue
            tag = "cold" if s == "cold" else "warm-" + s
            plog(f"  ---- SA {tag} 预算 {a.budget}s ----")
            t1 = time.time()
            bits, energy, const_term, rnd, wall = solve_qubo(
                q["h"], q["Q"], budget_s=a.budget, seed=a.seed,
                max_rounds=a.max_rounds, steps_cap=a.steps_cap,
                log=plog, x0=x0, warm_frac=a.warm_frac,
                warm_flip=a.warm_flip, warm_T_scale=a.warm_t_scale)
            xo = bits[:q["n_orig"]]
            vv = inst.viol(inst.lhs_init(xo))
            nb = int((vv > inst.tol).sum())
            obj = origin_obj(inst, xo)
            gap = ((obj - ref[1]) / abs(ref[1]) * 100) if (ref and ref[1]) else None
            lpgap = ((obj - lp_bound) / abs(lp_bound) * 100) if lp_bound else None
            flips = int(np.sum(bits != x0)) if x0 is not None else None
            plog(f"  [{tag}] QUBO能量={energy:.6g}(+const {const_term:.6g}) "
                 f"原空间目标={obj:.8g} 纸面={ref[1] if ref else '-'} "
                 f"gap={'-' if gap is None else f'{gap:.3f}%'} "
                 f"LPgap={'-' if lpgap is None else f'{lpgap:.3f}%'} "
                 f"违反={nb}/{inst.m} 翻转={flips if flips is not None else '-'} "
                 f"轮数={rnd} 耗时={wall:.0f}s")
            rows.append(dict(name=name, src=tag, n=q["n_orig"], m=inst.m,
                             lp=lp_bound, cbc=cbc_obj, sol=sol_obj,
                             x0_obj=(None if x0 is None else diag[name][s]["obj"]),
                             x0_bad=(None if x0 is None else diag[name][s]["nbad"]),
                             x0_e=(None if x0 is None else diag[name][s]["energy"]),
                             energy=energy, obj=obj,
                             paper=(ref[1] if ref else None),
                             gap=gap, lpgap=lpgap, nbad=nb, flips=flips,
                             rnd=rnd, wall=round(wall), build=round(build_s),
                             n_total=q["n_total"], nnz=q["nnz"],
                             n_slack=q["n_slack"], n_aux=q["n_aux"]))
            plog(f"  ---- 累计 {(time.time()-t0)/60:.1f} min ----")

        LOGF.flush()
        write_report()
        plog(f"  [增量落盘] {a.out}")

    write_report()
    plog("\n报告写入 " + os.path.join(HERE, a.out))


if __name__ == "__main__":
    main()
