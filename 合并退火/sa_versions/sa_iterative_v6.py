"""
SA 迭代消元 v6 —— QAOA-in-QAOA 随机分区 + 合并图
==================================================
将 V4 的"全图SA投票"替换为论文 QAOA2 的"随机分区+合并图"机制：

每轮投票步骤（n_repeats 次）：
  1. 随机分割剩余变量 → h 个子图（每组 ≤ max_qubits=20）
  2. 各子图独立跑 SA → 局部最优解 x^(i)
  3. 构建 h×h 合并图（Merge Graph）：
       W̃_{ij} = Σ_{(u,v): u∈V_i, v∈V_j} J_{uv} * (2x^(i)_u - 1) * (2x^(j)_v - 1)
     合并图转为 {0,1} QUBO（f_i=0 保持子图解，f_i=1 翻转子图解）：
       linear_merge[i] = -2 * Σ_{j≠i} W̃_{ij}
       quad_merge[i,j] = 4 * W̃_{ij}
  4. 对合并图跑 SA → 翻转标志 f ∈ {0,1}^h
  5. 合并：若 f_i=1 则子图 i 所有位取反，否则保持
  6. 多次重复，聚合每个变量的 {0,1} 投票

其余逻辑（boost、阈值、死锁、消元）与 V4 完全一致。

数据结构优化：
  提取图时同时构建稀疏邻接字典 adj_dict: {(u,v): weight}（u<v），
  子图提取和跨图边计算均基于此字典，避免全矩阵遍历。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import sys, os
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
    BOOST_ALPHA_V4       as BOOST_ALPHA_V6,
    SA_STEPS_PER_N_V4    as SA_STEPS_PER_N_V6,
    SA_STEPS_MIN_V4      as SA_STEPS_MIN_V6,
    MIN_VOTE_ROUNDS, MAX_VOTE_ROUNDS_SA, VOTE_ROUNDS_SCALE,
)


# ═══════════════════════════════════════════════════════════
# V6 配置
# ═══════════════════════════════════════════════════════════

MAX_QUBITS_V6       = 20    # 每个子图最大变量数（对应论文中的量子比特数 n）
N_REPEATS_V6        = 15    # 每轮重复分区次数（论文的 VOTE_ROUNDS，越多越稳定）
SUB_SA_RUNS_V6      = 500   # 每个子图 SA 运行次数（取最优解），充分退火
SUB_SA_STEPS_PER_N  = 80    # 子图 SA 步数/变量
MERGE_SA_STEPS      = 300   # 合并图 SA 步数/子图


# ═══════════════════════════════════════════════════════════
# 辅助：稀疏邻接字典提取
# ═══════════════════════════════════════════════════════════

def extract_sparse(graph: QuboGraph):
    """
    从 QuboGraph 提取：
      linear_d : {vid: diagonal}
      adj_dict : {(u, v): weight}（u < v，上三角）
      unfixed  : sorted list of unfixed var_ids
    """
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
    """
    从稀疏表示中提取子图矩阵。
    返回 (linear_sub[n_sub], quad_sub[n_sub,n_sub], part)
    """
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


# ═══════════════════════════════════════════════════════════
# 辅助：随机分区
# ═══════════════════════════════════════════════════════════

def random_partition(unfixed, max_qubits, seed):
    lst = unfixed[:]
    rng = random.Random(seed)
    rng.shuffle(lst)
    return [lst[i:i+max_qubits] for i in range(0, len(lst), max_qubits)]


# ═══════════════════════════════════════════════════════════
# 辅助：子图 SA（多次取最优）
# ═══════════════════════════════════════════════════════════

def run_subgraph_sa(linear_sub, quad_sub, sa_steps, n_runs,
                    T_start, T_end, base_seed):
    """对 (n_sub,) 子图跑 n_runs 次 SA，返回最优 bits 和能量"""
    n_sub = len(linear_sub)
    nb = _make_neighbor_list(quad_sub)
    best_bits = None
    best_e = float('inf')
    for r in range(n_runs):
        init_mode    = r % 5
        cooling_type = r % 3
        bits, e = _run_sa_single(
            linear_sub, nb, T_start, T_end, sa_steps,
            seed=base_seed + r * 97,
            init_mode=init_mode,
            cooling_type=cooling_type,
        )
        if e < best_e:
            best_e = e
            best_bits = bits.copy()
    return best_bits, best_e


# ═══════════════════════════════════════════════════════════
# 核心：单次分区 + 合并图求解 → 全局解
# ═══════════════════════════════════════════════════════════

def partition_and_merge(
    linear_d, adj_dict, unfixed,
    max_qubits, sub_sa_runs, sub_sa_steps,
    merge_sa_steps, T_start, T_end, seed,
):
    """
    执行一次随机分区→各子图SA→合并图SA→拼出全局解。

    返回: global_sol: {vid: 0 or 1}（所有 unfixed 变量的解）
    """
    # ── 1. 随机分区 ──
    partitions = random_partition(unfixed, max_qubits, seed=seed)
    h = len(partitions)

    # vid → 子图索引
    vid2sub = {}
    for si, part in enumerate(partitions):
        for vid in part:
            vid2sub[vid] = si

    # ── 2. 各子图独立 SA → 局部最优解 ──
    local_sol = {}           # vid → {0,1}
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

    # ── 3. 构建合并图（h×h QUBO，{0,1} 变量 f_i 表示是否翻转子图 i）──
    #
    # W̃_{ij} = Σ_{跨边(u,v)} J_{uv} * (2x_u - 1) * (2x_v - 1)
    # 等价 {0,1} QUBO：
    #   linear_m[i] += -2 * W̃_{ij}  (对所有 j≠i)
    #   quad_m[i,j]  = 4 * W̃_{ij}
    #
    W_tilde = np.zeros((h, h))          # 只存上三角（i < j）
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

    # ── 4. 对合并图跑 SA → 翻转标志 f ∈ {0,1}^h ──
    steps_m = max(50, h * merge_sa_steps)
    nb_m = _make_neighbor_list(quad_m)
    flip_bits, _ = _run_sa_single(
        linear_m, nb_m, T_start, T_end, steps_m,
        seed=seed + 99991,
        init_mode=0, cooling_type=0,
    )

    # ── 5. 合并：f_i=1 翻转子图 i 所有变量 ──
    global_sol = {}
    for si, part in enumerate(partitions):
        do_flip = int(flip_bits[si])
        for vid in part:
            global_sol[vid] = (1 - local_sol[vid]) if do_flip else local_sol[vid]

    return global_sol


# ═══════════════════════════════════════════════════════════
# V6 投票轮（替代 sa_vote_round）
# ═══════════════════════════════════════════════════════════

def compute_sol_energy(g_sol, linear_d, adj_dict):
    """快速计算全局解的能量（仅含当前子图的贡献）"""
    e = sum(linear_d[vid] * g_sol[vid] for vid in linear_d if vid in g_sol)
    for (u, v), J in adj_dict.items():
        e += J * g_sol.get(u, 0) * g_sol.get(v, 0)
    return e


def partition_vote_round(
    linear_d, adj_dict, unfixed,
    n_repeats, max_qubits,
    sub_sa_runs, sub_sa_steps, merge_sa_steps,
    T_start, T_end, base_seed,
):
    """
    重复 n_repeats 次分区+合并，聚合投票。

    Z_2 对称性对齐（锚点法）：
      选 |linear| 最大的变量作为锚点，规定锚点的"低能量方向"。
      每次 partition_and_merge 结束后，如果锚点方向与规定不符，
      就翻转整个全局解。这样所有 n_repeats 次的解方向一致，
      投票置信度才有意义。

    返回 vote_map: {vid: List[int]}（每个变量的 {0,1} 投票序列）
    """
    # 确定锚点：|linear| 最大的变量，规定其取值方向
    anchor_vid = max(unfixed, key=lambda v: abs(linear_d.get(v, 0.0)))
    # 低能量方向：linear[anchor] > 0 → x=0（正能量贡献少）; < 0 → x=1
    anchor_val = 0 if linear_d.get(anchor_vid, 0.0) >= 0 else 1

    vote_map = {vid: [] for vid in unfixed}

    for rep in range(n_repeats):
        g_sol = partition_and_merge(
            linear_d, adj_dict, unfixed,
            max_qubits=max_qubits,
            sub_sa_runs=sub_sa_runs,
            sub_sa_steps=sub_sa_steps,
            merge_sa_steps=merge_sa_steps,
            T_start=T_start, T_end=T_end,
            seed=base_seed + rep * 10007,
        )
        # 锚点对齐：如果锚点值不符合规定，翻转整个全局解
        if g_sol.get(anchor_vid, anchor_val) != anchor_val:
            g_sol = {vid: 1 - v for vid, v in g_sol.items()}

        for vid in unfixed:
            vote_map[vid].append(g_sol.get(vid, 0))

    return vote_map


# ═══════════════════════════════════════════════════════════
# V6 主算法
# ═══════════════════════════════════════════════════════════

def sa_iterative_v6(
    linear_orig   : np.ndarray,
    quadratic_orig: np.ndarray,
    max_qubits    : int   = MAX_QUBITS_V6,
    n_repeats     : int   = N_REPEATS_V6,
    sub_sa_runs   : int   = SUB_SA_RUNS_V6,
    sub_sa_steps  : int   = SUB_SA_STEPS_PER_N,
    merge_sa_steps: int   = MERGE_SA_STEPS,
    boost_alpha   : float = BOOST_ALPHA_V6,
    sa_steps_per_n: int   = SA_STEPS_PER_N_V6,   # 仅用于 fallback（N≤max_qubits 时）
    sa_steps_min  : int   = SA_STEPS_MIN_V6,
    T_start       : float = SA_T_START,
    T_end         : float = SA_T_END,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    confidence_offset  : float = CONFIDENCE_OFFSET,
    base_seed     : int   = 42,
    verbose       : bool  = True,
) -> SAIterResult:
    """
    SA 迭代消元 v6 — QAOA-in-QAOA 随机分区 + 合并图。

    外层迭代框架与 V4 相同（boost、阈值、死锁、消元）。
    内层投票改为 partition_vote_round。
    """
    n_total = len(linear_orig)

    # ── 指数增强（与V4相同，对原始矩阵做一次，后续子图复用增强后的线性/二次项）──
    if boost_alpha > 1e-12:
        boosted_linear, boosted_quad = boost_importance(
            linear_orig, quadratic_orig, alpha=boost_alpha
        )
        if verbose:
            scale = np.mean(
                np.abs(boosted_linear) / (np.abs(linear_orig) + 1e-12)
            )
            print(f"  指数增强: alpha={boost_alpha}, 平均放大≈{scale:.2f}x")
        use_linear_orig = boosted_linear
        use_quad_orig   = boosted_quad
    else:
        use_linear_orig = linear_orig
        use_quad_orig   = quadratic_orig

    # 图必须用增强后的矩阵构建（修复：此前 boost 结果被丢弃、指数增强静默失效）
    graph = QuboGraph.from_matrix(use_linear_orig, use_quad_orig)

    constant_term  = 0.0
    all_fixed      : Dict[int, int] = {}
    id_mapping     : Dict[int, int] = {vid: vid for vid in graph.nodes}
    round_records  : List[RoundRecord] = []
    energy_history : List[float] = []
    round_num      = 0
    t_start_total  = time.time()

    if verbose:
        print(f"\n{'='*60}")
        print(f"SA 迭代消元 v6 (QAOA-in-QAOA 随机分区 + 合并图)")
        print(f"  N={n_total}, max_qubits={max_qubits}, n_repeats={n_repeats}")
        print(f"  sub_sa_runs={sub_sa_runs}, merge_sa_steps={merge_sa_steps}")
        print(f"  阈值: base={consensus_threshold}, offset={confidence_offset}")
        print(f"{'='*60}")

    while graph.unfixed_count > 0:
        round_num += 1
        t_round_start = time.time()

        # ── 提取稀疏表示（当前轮图）──
        # 注意：用增强后的原始矩阵的对应子集作为子图的权重
        # 但 graph 内存的是 eliminate 后的权重（已包含消元贡献），
        # 所以直接从 graph 提取即可（不另外用 boosted 矩阵）
        linear_d, adj_dict, unfixed = extract_sparse(graph)
        n_unfixed = len(unfixed)

        if verbose:
            h_est = max(1, n_unfixed // max_qubits)
            print(f"\n--- 第 {round_num} 轮 | 剩余: {n_unfixed} | "
                  f"预计子图数: {h_est} | 重复: {n_repeats} 次 ---")

        # ── 当子图规模 ≤ max_qubits 时，直接跑全图 SA（不分割）──
        if n_unfixed <= max_qubits:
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
            vote_map = {vid: votes for vid, votes in vote_map_raw.items()}
        else:
            # ── 分区 + 合并图投票 ──
            vote_map = partition_vote_round(
                linear_d, adj_dict, unfixed,
                n_repeats=n_repeats,
                max_qubits=max_qubits,
                sub_sa_runs=sub_sa_runs,
                sub_sa_steps=sub_sa_steps,
                merge_sa_steps=merge_sa_steps,
                T_start=T_start, T_end=T_end,
                base_seed=base_seed + round_num * 10000,
            )

        # ── 计算置信度 ──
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

        # ── 自适应阈值（V6 专用：保证每轮至少固定 N/10 个变量）──
        #
        # 分区+合并方法由于局部信息不足，置信度通常比全图SA低。
        # 策略：
        #   1. 优先用标准阈值（0.92）筛选
        #   2. 若筛出数量 < min_fix，降低阈值到能覆盖 min_fix 个变量
        #      的最低值（但不低于 0.60）
        if median_conf >= consensus_threshold:
            effective_threshold = consensus_threshold
        else:
            effective_threshold = max(consensus_threshold,
                                      median_conf + confidence_offset)

        # 计算用标准阈值能固定多少
        n_fixable = sum(1 for s in vote_stats.values()
                        if s["conf"] >= effective_threshold)
        min_fix = max(5, n_unfixed // 10)   # 至少固定 N/10 个

        if n_fixable < min_fix and n_unfixed > min_fix:
            # 找到让 min_fix 个变量被固定所需的最低置信度
            sorted_confs = sorted(
                [s["conf"] for s in vote_stats.values()], reverse=True
            )
            effective_threshold = max(0.60, sorted_confs[min_fix - 1])
            if verbose:
                print(f"  [阈值自适应降低] 标准阈值下只能固定 {n_fixable}，"
                      f"降至 {effective_threshold:.3f} 以固定 {min_fix}+")

        # ── 筛选可固定变量 ──
        newly_fixed = [
            (vid, s["val"])
            for vid, s in vote_stats.items()
            if s["conf"] >= effective_threshold
        ]
        still_unfixed = [vid for vid, s in vote_stats.items()
                         if s["conf"] < effective_threshold]

        if verbose:
            print(f"  阈值={effective_threshold:.3f} → "
                  f"固定 {len(newly_fixed)}/{n_unfixed}  悬置 {len(still_unfixed)}")

        # ── 死锁检测 ──
        deadlock_count = 0
        if not newly_fixed:
            deadlock_count = len(still_unfixed)
            if verbose:
                print(f"  [死锁] 强制固定 {deadlock_count} 个变量")
            for vid in still_unfixed:
                newly_fixed.append((vid, vote_stats[vid]["val"]))

        # ── 固定 + 消元 ──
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

    # ── 常数项/能量历史统一为原始空间口径 ──
    # 搜索用增强矩阵建图，但报告口径必须与 final_energy（原矩阵）一致：
    # 按固定顺序在原始矩阵图上重放消元，得到原空间的 constant_term 与每轮历史。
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
        print(f"SA-v6 完成! {round_num} 轮  总时间={total_time:.2f}s")
        print(f"{'='*60}")

    result_bits = np.array([all_fixed.get(i, 0) for i in range(n_total)])
    final_energy = float(
        result_bits @ np.triu(quadratic_orig, 1) @ result_bits + linear_orig @ result_bits
    )
    return SAIterResult(
        method="SA-v6-partition-merge",
        fixed=all_fixed,
        constant_term=constant_term,
        total_energy=final_energy,
        total_time=total_time,
        round_records=round_records,
        energy_per_round=energy_history,
    )


def solve_with_sa_v6(linear, quadratic, verbose=False, **kwargs):
    n = len(linear)
    result = sa_iterative_v6(linear, quadratic, verbose=verbose, **kwargs)
    bits = np.array([result.fixed.get(i, 0) for i in range(n)])
    return bits, result.total_energy, result


# ═══════════════════════════════════════════════════════════
# 快速自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import numpy as np

    N = 200
    np.random.seed(42)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.15:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4

    print(f"测试 SA-v6 (N={N}, max_qubits=20, n_repeats=10)...")
    import time
    t0 = time.time()
    bits, energy, res = solve_with_sa_v6(
        h, J, verbose=True,
        max_qubits=20, n_repeats=10, sub_sa_runs=3,
    )
    print(f"\nenergy={energy:.4f}  time={time.time()-t0:.2f}s  rounds={len(res.round_records)}")
