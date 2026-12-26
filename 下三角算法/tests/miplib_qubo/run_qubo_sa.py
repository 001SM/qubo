# -*- coding: utf-8 -*-
"""
完整 QUBO + 迭代消元全局退火 求解器（稀疏实现）
=============================================
流程：
  MPS → 完整 QUBO（二元/一元松弛 + λ 罚项，见 qubo_build.py）
      → QuboGraph（稀疏上三角，不建稠密矩阵）
      → 迭代消元全局退火：每轮跑 K 次 SA 投票 → 高共识变量固定并消元 → 缩图 → 重复
      → 得到 0/1 解 → 还原原始变量空间 → **独立校验约束可行性** → 报目标值与 gap

与目录内 sa_iterative_v4 的关系：
  算法逻辑一致（投票/共识阈值/死锁/消元），但把 extract_graph_matrices 的稠密
  子矩阵换成"从图邻接表直接取稀疏邻居表"，因此可处理上万变量的 QUBO。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\玻色\合并退火")
sys.path.insert(0, r"D:\玻色\合并退火\qaoa_versions")
sys.path.insert(0, r"D:\玻色\合并退火\sa_versions")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")

import miplib_sa_test as core                    # noqa: E402
from qubo_build import build_qubo                # noqa: E402
from qaoa_iterative_v3 import (                  # noqa: E402
    QuboGraph, CONSENSUS_THRESHOLD_BASE, CONFIDENCE_OFFSET)
from sa_iterative_v1 import _run_sa_single, SA_T_START, SA_T_END  # noqa: E402


def sparse_views(graph):
    """从图邻接表直接取（h, 邻居表, 未固定 id），不建稠密矩阵"""
    unfixed = graph.get_unfixed_ids()
    pos = {v: i for i, v in enumerate(unfixed)}
    h = np.array([graph.nodes[v].diagonal for v in unfixed], dtype=np.float64)
    nbrs = []
    for v in unfixed:
        lst = [(pos[nb.var_id], float(w))
               for nb, w in graph.nodes[v].neighbors.items()
               if not nb.is_fixed]
        nbrs.append(lst)
    return h, nbrs, unfixed


def importance_from_nbrs(h, nbrs):
    """节点重要性（用于指数增强）：|h_i| + Σ|J_ij|"""
    imp = np.abs(h).copy()
    for i, lst in enumerate(nbrs):
        for j, w in lst:
            imp[i] += abs(w) * 0.5
    return imp


def boost_sparse(h, nbrs, alpha):
    """稀疏版指数增强：h_i *= exp(α·imp_i/mean)，J_ij *= exp(α·(imp_i+imp_j)/(2·mean))"""
    if alpha <= 1e-12:
        return h, nbrs
    imp = importance_from_nbrs(h, nbrs)
    m = max(1e-12, float(np.mean(np.abs(imp))))
    sh = np.exp(alpha * imp / m)
    h2 = h * sh
    nbrs2 = []
    for i, lst in enumerate(nbrs):
        nbrs2.append([(j, w * np.exp(alpha * (imp[i] + imp[j]) / (2 * m)))
                      for j, w in lst])
    return h2, nbrs2


def solve_qubo(h, Q, budget_s=300, vote_scale=3.0, min_rounds=15,
               max_rounds=20, steps_per_n=150, steps_min=8000,
               steps_cap=200_000, boost_alpha=1.0, T_start=SA_T_START,
               T_end=SA_T_END,
               consensus_threshold=CONSENSUS_THRESHOLD_BASE,
               confidence_offset=CONFIDENCE_OFFSET, seed=42, verbose=True,
               log=print, x0=None, warm_frac=0.75, warm_flip=0.0,
               const=0.0, warm_T_scale=0.05):
    """
    x0         : 热启动 0/1 向量（长度 = len(h)），来自 LP 取整 / CBC / 已知解。
                 给定后，每轮约 warm_frac 比例的 SA 以 x0 为初值做**低温局部精修**
                 （温度整体乘 warm_T_scale、且不用系数增强），其余轮仍用
                 原策略（高温柔性探索 + 指数增强）从多样化初值全局搜索。
    warm_frac  : 每轮使用热启动初值的投票比例（0 = 纯冷启动）
    warm_T_scale: 热启动票的温度缩放（越小越接近在热解邻域做贪心下降）
    """
    graph = QuboGraph.from_sparse(h, Q)
    n_total = len(h)
    if x0 is not None:
        x0 = np.asarray(x0, dtype=np.int8)
        if x0.size != n_total:
            raise ValueError(f"x0 长度 {x0.size} != {n_total}")
    const_term = 0.0
    all_fixed = {}
    id_map = {v: v for v in graph.nodes}
    rnd = 0
    t0 = time.time()
    if verbose:
        log(f"  QUBO 规模 {n_total}，开始迭代消元（预算 {budget_s}s）")
    while graph.unfixed_count > 0:
        if time.time() - t0 > budget_s:
            # 超时：剩余变量按"上次投票多数值"固定（不再一律按 0）
            remaining = graph.get_unfixed_ids()
            last_votes = locals().get("last_vote_val", {})
            for vid in remaining:
                node = graph.nodes[vid]
                val = int(last_votes.get(id_map.get(vid, vid), 0))
                node.fix(val)
                const_term += graph.eliminate_fixed(node)
                all_fixed[id_map.get(vid, vid)] = val
            log(f"  [超时] 剩余 {len(remaining)} 个变量按投票值固定")
            break
        rnd += 1
        unfixed = graph.get_unfixed_ids()
        n_unf = len(unfixed)
        rounds = int(np.clip(np.ceil(np.sqrt(n_unf) * vote_scale),
                             min_rounds, max_rounds))
        intensity = 1.0 + (1.0 - n_unf / n_total)
        steps = int(min(steps_cap,
                        max(steps_min, n_unf * steps_per_n) * intensity))
        h_sub, nbrs, ids = sparse_views(graph)
        if boost_alpha > 1e-12:
            h_run, nbrs_run = boost_sparse(h_sub, nbrs, boost_alpha)
        else:
            h_run, nbrs_run = h_sub, nbrs

        votes = {v: [] for v in ids}
        n_warm = 0
        if x0 is not None:                     # 超时兜底也优先于热启动值
            last_vote_val = {id_map.get(v, v): int(x0[id_map.get(v, v)]) for v in ids}
            n_warm = max(1, int(round(rounds * warm_frac)))
        for r in range(rounds):
            if time.time() - t0 > budget_s:      # 轮内也要检查预算
                log(f"  [预算到] 本轮已完成 {r}/{rounds} 次投票")
                break
            init_mode = r % 5
            ib = None
            if x0 is not None and r < n_warm:
                ib = np.array([x0[id_map.get(v, v)] for v in ids],
                              dtype=np.int8)
            cooling = r % 3
            reheat = steps // 3 if (r % 3 == 2) else 0
            if ib is not None:                   # 热启动票：低温局部精修
                h_use, nb_use = h_sub, nbrs
                T_s = T_start * (0.5 + 1.0 * ((r * 7919) % 100) / 100.0) \
                    * warm_T_scale
                T_e = max(1e-9, T_end * warm_T_scale)
            else:                                # 多样化票：原策略
                h_use, nb_use = h_run, nbrs_run
                T_s = T_start * (0.7 + 0.6 * ((r * 7919) % 100) / 100.0)
                T_e = T_end * (0.5 + 1.0 * ((r * 6271) % 100) / 100.0)
            bits, _e = _run_sa_single(
                h_use, nb_use, T_s, T_e,
                steps, seed + rnd * 10000 + r, init_mode, cooling, reheat,
                init_bits=ib, init_flip=(warm_flip if ib is not None else 0.0))
            for i, v in enumerate(ids):
                votes[v].append(int(bits[i]))

        last_vote_val = {id_map.get(v, v): (1 if np.mean(vs) >= 0.5 else 0)
                         for v, vs in votes.items() if vs}
        stats = {}
        for v, vs in votes.items():
            if not vs:
                stats[v] = (0.5, 0)
                continue
            avg = float(np.mean(vs))
            stats[v] = (max(avg, 1 - avg), 1 if avg >= 0.5 else 0)
        confs = np.array([s[0] for s in stats.values()])
        med = float(np.median(confs))
        thr = consensus_threshold if med >= consensus_threshold else \
            min(1.0, max(consensus_threshold, med + confidence_offset))
        newly = [(v, s[1]) for v, s in stats.items() if s[0] >= thr]
        if not newly:                      # 死锁：全部按投票固定
            newly = [(v, s[1]) for v, s in stats.items()]
        for vid, val in newly:
            node = graph.nodes[vid]
            node.fix(val)
            const_term += graph.eliminate_fixed(node)
            all_fixed[id_map.get(vid, vid)] = val
        if verbose:
            log(f"  轮{rnd}: 剩余{n_unf} 投票{rounds}次 步数{steps} "
                f"中位置信{med:.3f} 阈值{thr:.3f} 固定{len(newly)} "
                f"用时{time.time()-t0:.1f}s")
        if graph.unfixed_count > 0:
            new_graph, old2new = graph.clone_unfixed()
            id_map = {nv: id_map.get(ov, ov) for ov, nv in old2new.items()}
            graph = new_graph
    bits = np.array([all_fixed.get(i, 0) for i in range(n_total)], dtype=np.int8)
    energy = float(bits @ (Q @ bits) + h @ bits) + const
    return bits, energy, const_term, rnd, time.time() - t0


def main():
    LOGF = None

    def plog(msg):
        nonlocal LOGF
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:
            print(msg.encode("ascii", "replace").decode(), flush=True)
        if LOGF:
            LOGF.write(msg + "\n")
            LOGF.flush()

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\玻色\下三角算法\tests\miplib_qubo")
    ap.add_argument("--instances", required=True)
    ap.add_argument("--slack", default="binary", choices=["unary", "binary"])
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lam-scale", type=float, default=1.0)
    ap.add_argument("--max-rounds", type=int, default=20,
                    help="每轮最多投票次数（大实例建议 5~8）")
    ap.add_argument("--steps-cap", type=int, default=200_000,
                    help="单次 SA 最大步数上限")
    ap.add_argument("--boost", type=float, default=1.0)
    a = ap.parse_args()
    DIR = a.dir
    core.DIR = DIR
    solu = core.load_solu()
    LOGF = open(os.path.join(DIR, "qubo_run.log"), "a", encoding="utf-8")
    plog(f"\n{'='*60}\n运行开始 {time.strftime('%H:%M:%S')} "
         f"slack={a.slack} budget={a.budget}s")
    rows = []
    for name in [x.strip() for x in a.instances.split(",") if x.strip()]:
        inst = core.Instance(name, os.path.join(DIR, name + ".mps"))
        q = build_qubo(inst, slack=a.slack, lam_scale=a.lam_scale)
        plog(f"\n===== {name} =====")
        plog(f"  原变量 {q['n_orig']} + 松弛 {q['n_slack']} = QUBO {q['n_total']}"
             f"（耦合 {q['nnz']}）")
        bits, energy, const_term, rnd, wall = solve_qubo(
            q["h"], q["Q"], budget_s=a.budget, seed=a.seed,
            max_rounds=a.max_rounds, steps_cap=a.steps_cap,
            boost_alpha=a.boost, const=q["const"], log=plog)
        # ── 还原原始变量并**独立校验** ──
        x_orig = bits[:q["n_orig"]]
        lhs = inst.lhs_init(x_orig)
        vv = inst.viol(lhs)
        nbad = int((vv > inst.tol).sum())
        obj_val = float(inst.c @ x_orig)
        if not inst.minimize:
            obj_val = -obj_val
        obj_val = obj_val + inst.obj_const
        ref = solu.get(name)
        gap = None
        if ref and ref[1]:
            gap = (obj_val - ref[1]) / abs(ref[1]) * 100
        feas = "严格可行" if nbad == 0 else f"不可行（违反 {nbad}/{inst.m} 行）"
        plog(f"  SA 能量 {energy:.6g}（含常数；消元常数 {const_term:.6g}）轮数 {rnd} "
              f"耗时 {wall:.0f}s")
        plog(f"  原始空间目标 = {obj_val:.8g}  纸面 {ref[1] if ref else '-'}"
              f"({ref[0] if ref else '-'})  gap "
              f"{'-' if gap is None else f'{gap:.3f}%'}")
        plog(f"  独立校验：{feas}，总违约 {float(vv.sum()):.3g}")
        rows.append(dict(name=name, n_orig=q["n_orig"], n_slack=q["n_slack"],
                         n_total=q["n_total"], nnz=q["nnz"], obj=obj_val,
                         paper=ref[1] if ref else None,
                         tag=ref[0] if ref else "-", gap=gap, nbad=nbad,
                         wall=round(wall), rnd=rnd))
    out = os.path.join(DIR, "qubo_results.md")
    lines = ["# 完整 QUBO + 迭代消元全局退火 结果", "",
             f"编码：{a.slack} 松弛 + λ 罚项；求解：迭代消元 SA（稀疏图）", "",
             "| 实例 | 原变量 | 松弛变量 | QUBO规模 | 耦合数 | 目标值 | 纸面最优 | 状态 | gap% | 违反行数 | 轮数 | 耗时s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = "-" if r["gap"] is None else f"{r['gap']:.3f}"
        lines.append(f"| {r['name']} | {r['n_orig']} | {r['n_slack']} | "
                     f"{r['n_total']} | {r['nnz']} | {r['obj']:.8g} | "
                     f"{r['paper']} | {r['tag']} | {g} | {r['nbad']} | "
                     f"{r['rnd']} | {r['wall']} |")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    plog("结果写入 " + out)


if __name__ == "__main__":
    main()
