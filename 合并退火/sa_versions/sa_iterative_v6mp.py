"""
SA 迭代消元 v6mp —— QAOA-in-QAOA 随机分区 + 合并图（多进程并行版）
===================================================================
基于 v6，将 partition_vote_round 中 n_repeats 次独立分区任务
改为 ProcessPoolExecutor 并行执行，充分利用多核 CPU。

并行化策略：
  - 每次 partition_and_merge 是完全独立的（不同随机种子，无共享状态）
  - 用 multiprocessing.Pool 将 n_repeats 次任务分发到 n_workers 个进程
  - 结果按锚点对齐后汇总投票

参数变更（相对v6）：
  N_REPEATS_V6MP    = 100   (v6: 15)
  SUB_SA_RUNS_V6MP  = 100   (v6: 500)
  MERGE_SA_STEPS_MP = 100   (v6: 300)

版本命名：
  文件：sa_iterative_v6mp.py
  方法：SA-v6mp-parallel
  入口函数：sa_iterative_v6mp / solve_with_sa_v6mp
"""

from __future__ import annotations

import random
import time
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qaoa_iterative_v3 import (
    QuboGraph, QuboNode,
    CONSENSUS_THRESHOLD_BASE, CONFIDENCE_OFFSET,
    compute_importance_scores, boost_importance,
)
from sa_iterative_v1 import (
    _make_neighbor_list, _run_sa_single,
    RoundRecord, SAIterResult, SA_T_START, SA_T_END,
)
from sa_iterative_v4 import (
    compute_sa_vote_rounds,
    BOOST_ALPHA_V4       as BOOST_ALPHA_V6MP,
    SA_STEPS_PER_N_V4    as SA_STEPS_PER_N_V6MP,
    SA_STEPS_MIN_V4      as SA_STEPS_MIN_V6MP,
    MIN_VOTE_ROUNDS, MAX_VOTE_ROUNDS_SA, VOTE_ROUNDS_SCALE,
)


# ═══════════════════════════════════════════════════════════
# v6mp 配置（新参数）
# ═══════════════════════════════════════════════════════════

MAX_QUBITS_V6MP     = 20    # 每个子图最大变量数
N_REPEATS_V6MP      = 100   # 每轮重复分区次数（v6: 15）
SUB_SA_RUNS_V6MP    = 100   # 每个子图 SA 运行次数（v6: 500）
SUB_SA_STEPS_PER_N  = 80    # 子图 SA 步数/变量
MERGE_SA_STEPS_MP   = 100   # 合并图 SA 步数/子图（v6: 300）
N_WORKERS_DEFAULT   = None  # None = 自动（os.cpu_count()）


# ═══════════════════════════════════════════════════════════
# 辅助（与v6完全相同，复制保持独立）
# ═══════════════════════════════════════════════════════════

def extract_sparse(graph: QuboGraph):
    linear_d = {}
    adj_dict = {}
    for vid, node in graph.nodes.items():
        if node.is_fixed:
            continue
        linear_d[vid] = node.diagonal
        for nb, w in node.neighbors.items():
            if nb.is_fixed:
                continue
            u, v = (vid, nb.var_id) if vid < nb.var_id else (nb.var_id, vid)
            if (u, v) not in adj_dict:
                adj_dict[(u, v)] = w
    unfixed = sorted(linear_d.keys())
    return linear_d, adj_dict, unfixed


def extract_subgraph(linear_d, adj_dict, part):
    n_sub = len(part)
    vid2idx = {vid: i for i, vid in enumerate(part)}
    part_set = set(part)
    linear_sub = np.array([linear_d[vid] for vid in part], dtype=float)
    quad_sub = np.zeros((n_sub, n_sub))
    for (u, v), w in adj_dict.items():
        if u in part_set and v in part_set:
            i, j = vid2idx[u], vid2idx[v]
            quad_sub[i, j] = w
            quad_sub[j, i] = w
    return linear_sub, quad_sub


def random_partition(unfixed, max_qubits, seed):
    lst = unfixed[:]
    rng = random.Random(seed)
    rng.shuffle(lst)
    return [lst[i:i+max_qubits] for i in range(0, len(lst), max_qubits)]


def run_subgraph_sa(linear_sub, quad_sub, sa_steps, n_runs, T_start, T_end, base_seed):
    n_sub = len(linear_sub)
    nb = _make_neighbor_list(quad_sub)
    best_bits = None
    best_e = float('inf')
    for r in range(n_runs):
        bits, e = _run_sa_single(
            linear_sub, nb, T_start, T_end, sa_steps,
            seed=base_seed + r * 97,
            init_mode=r % 5,
            cooling_type=r % 3,
        )
        if e < best_e:
            best_e = e
            best_bits = bits.copy()
    return best_bits, best_e


def partition_and_merge(
    linear_d, adj_dict, unfixed,
    max_qubits, sub_sa_runs, sub_sa_steps,
    merge_sa_steps, T_start, T_end, seed,
):
    """单次分区+合并图求解→全局解。与v6完全相同。"""
    partitions = random_partition(unfixed, max_qubits, seed=seed)
    h = len(partitions)

    vid2sub = {}
    for si, part in enumerate(partitions):
        for vid in part:
            vid2sub[vid] = si

    # 子图 SA
    local_sol = {}
    for p_idx, part in enumerate(partitions):
        n_sub = len(part)
        lin_s, quad_s = extract_subgraph(linear_d, adj_dict, part)
        steps = max(200, n_sub * sub_sa_steps)
        bits, _ = run_subgraph_sa(
            lin_s, quad_s, steps, sub_sa_runs,
            T_start, T_end, base_seed=seed + p_idx * 137,
        )
        for i, vid in enumerate(part):
            local_sol[vid] = int(bits[i])

    # 合并图
    W_tilde = np.zeros((h, h))
    for (u, v), J in adj_dict.items():
        si = vid2sub.get(u, -1)
        sj = vid2sub.get(v, -1)
        if si < 0 or sj < 0 or si == sj:
            continue
        zu = 2 * local_sol[u] - 1
        zv = 2 * local_sol[v] - 1
        lo, hi = (si, sj) if si < sj else (sj, si)
        W_tilde[lo, hi] += J * zu * zv

    linear_m = np.zeros(h)
    quad_m   = np.zeros((h, h))
    for i in range(h):
        for j in range(i+1, h):
            w = W_tilde[i, j]
            quad_m[i, j] = 4.0 * w
            quad_m[j, i] = 4.0 * w
            linear_m[i] -= 2.0 * w
            linear_m[j] -= 2.0 * w

    steps_m = max(50, h * merge_sa_steps)
    nb_m = _make_neighbor_list(quad_m)
    flip_bits, _ = _run_sa_single(
        linear_m, nb_m, T_start, T_end, steps_m,
        seed=seed + 99991,
        init_mode=0, cooling_type=0,
    )

    global_sol = {}
    for si, part in enumerate(partitions):
        do_flip = int(flip_bits[si])
        for vid in part:
            global_sol[vid] = (1 - local_sol[vid]) if do_flip else local_sol[vid]

    return global_sol


# ═══════════════════════════════════════════════════════════
# 多进程 worker（必须是顶层函数，才能被 pickle）
# ═══════════════════════════════════════════════════════════

def _worker_partition_and_merge(args):
    """
    进程池 worker。接收打包的参数元组，返回 (rep_idx, g_sol)。
    必须是模块顶层函数，否则 Windows multiprocessing 无法 pickle。
    """
    (rep_idx, linear_d, adj_dict, unfixed,
     max_qubits, sub_sa_runs, sub_sa_steps,
     merge_sa_steps, T_start, T_end, seed) = args

    g_sol = partition_and_merge(
        linear_d, adj_dict, unfixed,
        max_qubits=max_qubits,
        sub_sa_runs=sub_sa_runs,
        sub_sa_steps=sub_sa_steps,
        merge_sa_steps=merge_sa_steps,
        T_start=T_start, T_end=T_end,
        seed=seed,
    )
    return rep_idx, g_sol


# ═══════════════════════════════════════════════════════════
# 并行投票轮
# ═══════════════════════════════════════════════════════════

def partition_vote_round_mp(
    linear_d, adj_dict, unfixed,
    n_repeats, max_qubits,
    sub_sa_runs, sub_sa_steps, merge_sa_steps,
    T_start, T_end, base_seed,
    n_workers=None,
):
    """
    并行版 partition_vote_round。
    将 n_repeats 次独立的 partition_and_merge 分发到多个进程并行执行。
    Z2 对称性锚点对齐与 v6 相同。
    """
    # 确定锚点
    anchor_vid = max(unfixed, key=lambda v: abs(linear_d.get(v, 0.0)))
    anchor_val = 0 if linear_d.get(anchor_vid, 0.0) >= 0 else 1

    # 构建任务列表
    tasks = []
    for rep in range(n_repeats):
        seed = base_seed + rep * 10007
        tasks.append((
            rep, linear_d, adj_dict, unfixed,
            max_qubits, sub_sa_runs, sub_sa_steps,
            merge_sa_steps, T_start, T_end, seed,
        ))

    # 决定进程数：min(n_workers, n_repeats, cpu_count)
    cpu = os.cpu_count() or 4
    workers = min(n_workers or cpu, n_repeats, cpu)

    vote_map = {vid: [] for vid in unfixed}

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_worker_partition_and_merge, t): t[0] for t in tasks}
        for future in as_completed(futures):
            rep_idx, g_sol = future.result()
            # 锚点对齐
            if g_sol.get(anchor_vid, anchor_val) != anchor_val:
                g_sol = {vid: 1 - v for vid, v in g_sol.items()}
            for vid in unfixed:
                vote_map[vid].append(g_sol.get(vid, 0))

    return vote_map


# ═══════════════════════════════════════════════════════════
# v6mp 主算法
# ═══════════════════════════════════════════════════════════

def sa_iterative_v6mp(
    linear_orig   : np.ndarray,
    quadratic_orig: np.ndarray,
    max_qubits    : int   = MAX_QUBITS_V6MP,
    n_repeats     : int   = N_REPEATS_V6MP,
    sub_sa_runs   : int   = SUB_SA_RUNS_V6MP,
    sub_sa_steps  : int   = SUB_SA_STEPS_PER_N,
    merge_sa_steps: int   = MERGE_SA_STEPS_MP,
    boost_alpha   : float = BOOST_ALPHA_V6MP,
    sa_steps_per_n: int   = SA_STEPS_PER_N_V6MP,
    sa_steps_min  : int   = SA_STEPS_MIN_V6MP,
    T_start       : float = SA_T_START,
    T_end         : float = SA_T_END,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    confidence_offset  : float = CONFIDENCE_OFFSET,
    base_seed     : int   = 42,
    n_workers     : int   = None,   # None=自动（os.cpu_count()）
    verbose       : bool  = True,
) -> SAIterResult:
    """
    SA 迭代消元 v6mp — 多进程并行版。

    与 v6 算法完全相同，唯一区别：
      partition_vote_round → partition_vote_round_mp（ProcessPoolExecutor）
    """
    n_total = len(linear_orig)

    if boost_alpha > 1e-12:
        use_linear_orig, use_quad_orig = boost_importance(
            linear_orig, quadratic_orig, alpha=boost_alpha
        )
        if verbose:
            scale = np.mean(
                np.abs(use_linear_orig) / (np.abs(linear_orig) + 1e-12)
            )
            print(f"  指数增强: alpha={boost_alpha}, 平均放大={scale:.2f}x")
    else:
        use_linear_orig = linear_orig
        use_quad_orig   = quadratic_orig

    # 图必须用增强后的矩阵构建（修复：此前 boost 结果被丢弃、指数增强静默失效）
    graph = QuboGraph.from_matrix(use_linear_orig, use_quad_orig)

    cpu_used = min(n_workers or os.cpu_count() or 4, n_repeats)

    constant_term  = 0.0
    all_fixed      : Dict[int, int] = {}
    id_mapping     : Dict[int, int] = {vid: vid for vid in graph.nodes}
    round_records  : List[RoundRecord] = []
    energy_history : List[float] = []
    round_num      = 0
    t_start_total  = time.time()

    if verbose:
        print(f"\n{'='*60}")
        print(f"SA 迭代消元 v6mp (多进程并行, workers={cpu_used})")
        print(f"  N={n_total}, max_qubits={max_qubits}, n_repeats={n_repeats}")
        print(f"  sub_sa_runs={sub_sa_runs}, merge_sa_steps={merge_sa_steps}")
        print(f"  阈值: base={consensus_threshold}, offset={confidence_offset}")
        print(f"{'='*60}")

    while graph.unfixed_count > 0:
        round_num += 1
        t_round_start = time.time()

        linear_d, adj_dict, unfixed = extract_sparse(graph)
        n_unfixed = len(unfixed)

        if verbose:
            h_est = max(1, n_unfixed // max_qubits)
            print(f"\n--- 第 {round_num} 轮 | 剩余: {n_unfixed} | "
                  f"子图数~{h_est} | 重复: {n_repeats} 次 | 并行: {cpu_used} 进程 ---")

        if n_unfixed <= max_qubits:
            # 小图直接全图SA（fallback，与v6相同）
            from sa_iterative_v1 import extract_graph_matrices, sa_vote_round
            linear_cur, quad_cur, unfixed_ord = extract_graph_matrices(graph)
            sa_steps = max(sa_steps_min, n_unfixed * sa_steps_per_n)
            vote_map_raw = sa_vote_round(
                linear_cur, quad_cur, unfixed_ord,
                vote_rounds=max(n_repeats, 15),
                max_steps=sa_steps,
                T_start=T_start, T_end=T_end,
                base_seed=base_seed + round_num * 10000,
            )
            vote_map = dict(vote_map_raw)
        else:
            vote_map = partition_vote_round_mp(
                linear_d, adj_dict, unfixed,
                n_repeats=n_repeats,
                max_qubits=max_qubits,
                sub_sa_runs=sub_sa_runs,
                sub_sa_steps=sub_sa_steps,
                merge_sa_steps=merge_sa_steps,
                T_start=T_start, T_end=T_end,
                base_seed=base_seed + round_num * 10000,
                n_workers=n_workers,
            )

        # 计算置信度
        vote_stats = {}
        for vid in unfixed:
            votes = vote_map.get(vid, [])
            if not votes:
                vote_stats[vid] = {"avg": 0.5, "conf": 0.5, "val": 0}
                continue
            avg  = float(np.mean(votes))
            conf = max(avg, 1.0 - avg)
            val  = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}

        confs = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confs))
        mean_conf   = float(np.mean(confs))

        if verbose:
            print(f"  置信度: 均值={mean_conf:.3f}, 中位={median_conf:.3f}")

        # 自适应阈值
        if median_conf >= consensus_threshold:
            effective_threshold = consensus_threshold
        else:
            effective_threshold = max(consensus_threshold,
                                      median_conf + confidence_offset)

        n_fixable = sum(1 for s in vote_stats.values()
                        if s["conf"] >= effective_threshold)
        min_fix = max(5, n_unfixed // 10)

        if n_fixable < min_fix and n_unfixed > min_fix:
            sorted_confs = sorted(
                [s["conf"] for s in vote_stats.values()], reverse=True
            )
            effective_threshold = max(0.60, sorted_confs[min_fix - 1])
            if verbose:
                print(f"  [阈值自适应] 降至 {effective_threshold:.3f} 以固定 {min_fix}+")

        newly_fixed = [
            (vid, s["val"])
            for vid, s in vote_stats.items()
            if s["conf"] >= effective_threshold
        ]
        still_unfixed = [vid for vid, s in vote_stats.items()
                         if s["conf"] < effective_threshold]

        if verbose:
            print(f"  阈值={effective_threshold:.3f} -> "
                  f"固定 {len(newly_fixed)}/{n_unfixed}  悬置 {len(still_unfixed)}")

        # 死锁检测
        deadlock_count = 0
        if not newly_fixed:
            deadlock_count = len(still_unfixed)
            if verbose:
                print(f"  [死锁] 强制固定 {deadlock_count} 个变量")
            for vid in still_unfixed:
                newly_fixed.append((vid, vote_stats[vid]["val"]))

        # 固定 + 消元
        for vid, val in newly_fixed:
            node = graph.nodes[vid]
            node.fix(val)
            constant_term += graph.eliminate_fixed(node)
            all_fixed[id_mapping.get(vid, vid)] = val

        energy_history.append(constant_term)
        t_round = time.time() - t_round_start

        round_records.append(RoundRecord(
            round_num=round_num,
            n_remaining=n_unfixed,
            n_fixed_this=len(newly_fixed),
            n_deadlock=deadlock_count,
            median_conf=median_conf,
            threshold=effective_threshold,
            time_s=t_round,
            sa_steps=0,
            vote_rounds=n_repeats,
        ))

        if verbose:
            print(f"  常数项: {constant_term:.4f}  耗时: {t_round:.2f}s")

        if graph.unfixed_count > 0:
            new_graph, old_to_new = graph.clone_unfixed()
            id_mapping = {
                new_vid: id_mapping.get(old_vid, old_vid)
                for old_vid, new_vid in old_to_new.items()
            }
            graph = new_graph

    # ── 常数项/能量历史统一为原始空间口径（同 v6）──
    _g_orig = QuboGraph.from_matrix(linear_orig, quadratic_orig)
    _fixed_order = list(all_fixed.items())
    _idx = 0
    _orig_const = 0.0
    _orig_hist = []
    for _rec in round_records:
        for _ in range(_rec.n_fixed_this):
            if _idx >= len(_fixed_order):
                break
            _ovid, _oval = _fixed_order[_idx]
            _idx += 1
            _onode = _g_orig.nodes.get(_ovid)
            if _onode is None:
                continue
            _onode.fix(_oval)
            _orig_const += _g_orig.eliminate_fixed(_onode)
        _orig_hist.append(_orig_const)
    constant_term = _orig_const
    energy_history = _orig_hist

    total_time = time.time() - t_start_total

    if verbose:
        print(f"\n{'='*60}")
        print(f"SA-v6mp 完成! {round_num} 轮  总时间={total_time:.2f}s")
        print(f"{'='*60}")

    result_bits = np.array([all_fixed.get(i, 0) for i in range(n_total)])
    final_energy = float(
        result_bits @ np.triu(quadratic_orig, 1) @ result_bits + linear_orig @ result_bits
    )
    return SAIterResult(
        method="SA-v6mp-parallel",
        fixed=all_fixed,
        constant_term=constant_term,
        total_energy=final_energy,
        total_time=total_time,
        round_records=round_records,
        energy_per_round=energy_history,
    )


def solve_with_sa_v6mp(linear, quadratic, verbose=False, **kwargs):
    n = len(linear)
    result = sa_iterative_v6mp(linear, quadratic, verbose=verbose, **kwargs)
    bits = np.array([result.fixed.get(i, 0) for i in range(n)])
    return bits, result.total_energy, result


# ═══════════════════════════════════════════════════════════
# 快速自测（必须在 if __name__ == "__main__" 下，Windows多进程要求）
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import time

    N = 100
    np.random.seed(42)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.15:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4

    print(f"测试 SA-v6mp (N={N}, n_repeats=20, sub_sa_runs=10, merge_sa_steps=50)")
    t0 = time.time()
    bits, energy, res = solve_with_sa_v6mp(
        h, J, verbose=True,
        max_qubits=20, n_repeats=20, sub_sa_runs=10, merge_sa_steps=50,
    )
    print(f"\nenergy={energy:.4f}  time={time.time()-t0:.2f}s  rounds={len(res.round_records)}")
