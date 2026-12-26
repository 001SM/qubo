"""
SA迭代消元 v1 — 基础版
=======================
用模拟退火(SA)替代QAOA作为每轮的子问题求解器。

核心变化（相比QAOA版本）：
  - QAOA需要把N个变量切成max_qubits大小的小组（受量子比特数限制）
  - SA可以直接处理整个剩余子问题（N个变量），不需要分组
  - 每轮运行 vote_rounds 次独立SA，统计每个变量的投票共识度
  - 共识度高的变量固定，消元后继续下一轮

算法流程：
  1. 提取当前图的完整剩余子问题 (linear, quadratic)
  2. 运行 vote_rounds 次SA（不同随机种子）
  3. 每次SA给出完整解 → 收集每个变量的投票
  4. 计算每个变量的置信度 conf = max(avg, 1-avg)
  5. conf ≥ threshold 的变量固定 → 消元 → 压缩图
  6. 循环直到全部固定

v1 参数策略：
  - vote_rounds = 20（固定，不随N变化）
  - SA强度 = 中等（max_steps = max(N*100, 5000)）
  - 无系数增强（boost_alpha = 0）
  - 自适应阈值（继承v3逻辑）
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import sys
import os
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qaoa_iterative_v3 import (
    QuboGraph, QuboNode,
    CONSENSUS_THRESHOLD_BASE, CONFIDENCE_OFFSET,
)

# ═══════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════

VOTE_ROUNDS_V1 = 5           # 每轮SA次数（改小，提速4倍）
SA_T_START     = 5.0         # 退火起始温度
SA_T_END       = 0.001       # 退火终止温度
SA_STEPS_PER_N = 100         # 每个变量分配的步数 (max_steps = N * this)
SA_STEPS_MIN   = 5000        # 最少步数


# ═══════════════════════════════════════════════════════════
# SA核心实现（高效版）
# ═══════════════════════════════════════════════════════════

def _make_neighbor_list(quadratic: np.ndarray) -> List[List[Tuple[int, float]]]:
    """
    将二次项矩阵转为邻接表形式，SA中加速能量差计算。
    返回: neighbors[i] = [(j, J_ij), ...] 只含非零项
    """
    n = quadratic.shape[0]
    nb = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and abs(quadratic[i, j]) > 1e-12:
                nb[i].append((j, float(quadratic[i, j])))
    return nb


def _run_sa_single(
    linear: np.ndarray,
    neighbor_list: List[List[Tuple[int, float]]],
    T_start: float,
    T_end: float,
    max_steps: int,
    seed: int,
    init_mode: int = 0,
    cooling_type: int = 0,
    reheat_interval: int = 0,
    init_bits: Optional[np.ndarray] = None,
    init_flip: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """
    单次SA运行（高效实现 + 多样性机制）。

    多样性参数（让不同SA运行探索不同区域）:
      init_mode: 初始解策略
        0=随机, 1=全0, 2=全1, 3=按h符号贪心, 4=随机偏置
      init_bits: 热启动初值（长度须等于 n）。给定时覆盖 init_mode，
        并按 init_flip 概率随机翻转一部分比特以保留探索性。
      init_flip: 热启动时的随机翻转比例（0=完全照抄热启动解）
      cooling_type: 冷却方式
        0=指数, 1=线性, 2=快速(S型)
      reheat_interval: 每隔多少步重加热一次（0=不加热）
        重加热会让温度跳回T_start的50%，帮助逃离局部最优
    """
    rng = np.random.RandomState(seed)
    n = len(linear)

    # --- 多样化初始解 ---
    if init_bits is not None:
        bits = np.asarray(init_bits, dtype=np.int8).copy()
        if bits.size != n:
            raise ValueError(f"init_bits 长度 {bits.size} != {n}")
        if init_flip > 0.0:
            flip_mask = rng.random(n) < init_flip
            bits[flip_mask] = 1 - bits[flip_mask]
    elif init_mode == 0:
        bits = rng.randint(0, 2, n).astype(np.int8)
    elif init_mode == 1:
        bits = np.zeros(n, dtype=np.int8)
    elif init_mode == 2:
        bits = np.ones(n, dtype=np.int8)
    elif init_mode == 3:
        # 按 h 符号贪心：h_i > 0 → 0, h_i < 0 → 1
        bits = (linear < 0).astype(np.int8)
    elif init_mode == 4:
        # 随机偏置：以 0.7 概率跟随 h 符号
        greedy = (linear < 0).astype(np.int8)
        flip_mask = rng.random(n) < 0.3
        bits = greedy.copy()
        bits[flip_mask] = 1 - bits[flip_mask]
    else:
        bits = rng.randint(0, 2, n).astype(np.int8)

    # 当前能量（完整计算一次）
    energy = float(linear @ bits)
    for i in range(n):
        xi = bits[i]
        if xi == 0:
            continue
        for j, Jij in neighbor_list[i]:
            if j > i:
                energy += Jij * xi * bits[j]

    best_bits = bits.copy()
    best_energy = energy

    # --- 多样化冷却方式 ---
    if cooling_type == 0:
        # 指数冷却（原版）
        cooling_rate = (T_end / T_start) ** (1.0 / max_steps)
    elif cooling_type == 1:
        # 线性冷却
        cooling_rate = -1.0  # 标记用线性
    elif cooling_type == 2:
        # S型快速冷却（前期慢降，后期快降）
        cooling_rate = -2.0  # 标记用S型
    else:
        cooling_rate = (T_end / T_start) ** (1.0 / max_steps)

    T = T_start
    T_range = T_start - T_end

    for step in range(max_steps):
        # 随机选变量翻转
        flip_i = rng.randint(0, n)
        xi_old = bits[flip_i]
        xi_new = 1 - xi_old
        dx = xi_new - xi_old

        # 能量差（只需遍历邻居，O(邻居数)）
        delta = linear[flip_i] * dx
        for j, Jij in neighbor_list[flip_i]:
            delta += Jij * dx * bits[j]

        # Metropolis准则
        if delta < 0.0 or rng.random() < np.exp(-delta / (T + 1e-12)):
            bits[flip_i] = xi_new
            energy += delta
            if energy < best_energy:
                best_energy = energy
                best_bits = bits.copy()

        # 降温
        if cooling_rate > 0:
            # 指数
            T *= cooling_rate
        elif cooling_rate == -1.0:
            # 线性
            T = T_start - T_range * (step / max_steps)
        elif cooling_rate == -2.0:
            # S型: T = T_end + T_range * sigmoid(10*(0.5 - step/max_steps))
            frac = step / max_steps
            T = T_end + T_range / (1.0 + np.exp(10.0 * (frac - 0.5)))
        else:
            T *= (T_end / T_start) ** (1.0 / max_steps)

        # 重加热：跳出局部最优
        if reheat_interval > 0 and step > 0 and step % reheat_interval == 0:
            T = max(T, T_start * 0.5)

        T = max(T, T_end * 0.1)  # 不低于T_end的10%

    return best_bits.astype(int), best_energy


def extract_graph_matrices(graph: QuboGraph) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    从当前图提取未固定节点的 (linear, quadratic, unfixed_ids)。
    
    注意：unfixed_ids[i] 对应 linear[i] 和 quadratic[i,:]。
    quadratic 是对称矩阵（上三角 + 下三角都有）。
    """
    unfixed_ids = graph.get_unfixed_ids()
    n = len(unfixed_ids)
    id_to_idx = {vid: i for i, vid in enumerate(unfixed_ids)}

    linear = np.zeros(n)
    quadratic = np.zeros((n, n))

    for vid in unfixed_ids:
        node = graph.nodes[vid]
        i = id_to_idx[vid]
        linear[i] = node.diagonal
        for nb, w in node.neighbors.items():
            if not nb.is_fixed:
                j = id_to_idx[nb.var_id]
                quadratic[i, j] = w
                # quadratic[j, i] = w  # 对称，但邻接表遍历时会重复添加

    return linear, quadratic, unfixed_ids


def sa_vote_round(
    linear: np.ndarray,
    quadratic: np.ndarray,
    unfixed_ids: List[int],
    vote_rounds: int,
    max_steps: int,
    T_start: float = SA_T_START,
    T_end: float = SA_T_END,
    base_seed: int = 42,
    boost_linear: Optional[np.ndarray] = None,
    boost_quad: Optional[np.ndarray] = None,
    diversity: bool = True,
) -> Dict[int, List[int]]:
    """
    运行 vote_rounds 次SA，收集每个变量的投票结果。
    
    diversity=True 时，每次SA用不同初始解/冷却方式/重加热策略，
    确保多次SA探索不同区域，避免"假一致"。
    """
    run_linear  = boost_linear if boost_linear  is not None else linear
    run_quad    = boost_quad   if boost_quad    is not None else quadratic

    neighbor_list = _make_neighbor_list(run_quad)

    vote_map = {vid: [] for vid in unfixed_ids}

    for r in range(vote_rounds):
        if diversity:
            # 多样性组合：轮转不同的init_mode和cooling_type
            init_mode = r % 5        # 5种初始解轮转
            cooling_type = r % 3     # 3种冷却方式轮转
            # 部分SA加入重加热（每1/3处重加热一次）
            reheat_interval = max_steps // 3 if (r % 3 == 2) else 0
            # 随机化温度范围（±30%波动）
            ts = T_start * (0.7 + 0.6 * ((r * 7919) % 100) / 100.0)
            te = T_end * (0.5 + 1.0 * ((r * 6271) % 100) / 100.0)
            ts = max(ts, te * 10)
        else:
            init_mode = 0
            cooling_type = 0
            reheat_interval = 0
            ts, te = T_start, T_end

        bits, _ = _run_sa_single(
            run_linear, neighbor_list,
            ts, te, max_steps,
            seed=base_seed + r * 1000,
            init_mode=init_mode,
            cooling_type=cooling_type,
            reheat_interval=reheat_interval,
        )
        for idx, vid in enumerate(unfixed_ids):
            vote_map[vid].append(int(bits[idx]))

    return vote_map


# ═══════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════

@dataclass
class RoundRecord:
    """单轮迭代的详细记录"""
    round_num     : int
    n_remaining   : int
    n_fixed_this  : int
    n_deadlock    : int
    median_conf   : float
    threshold     : float
    time_s        : float
    sa_steps      : int
    vote_rounds   : int


@dataclass
class SAIterResult:
    """SA迭代消元完整结果"""
    method         : str
    fixed          : Dict[int, int]          # 原始 var_id → 值
    constant_term  : float
    total_energy   : float
    total_time     : float
    round_records  : List[RoundRecord]
    energy_per_round: List[float]            # 每轮结束后的累积能量估计


# ═══════════════════════════════════════════════════════════
# v1 主算法
# ═══════════════════════════════════════════════════════════

def sa_iterative_v1(
    linear_orig  : np.ndarray,
    quadratic_orig: np.ndarray,
    vote_rounds   : int   = VOTE_ROUNDS_V1,
    sa_steps_per_n: int   = SA_STEPS_PER_N,
    sa_steps_min  : int   = SA_STEPS_MIN,
    T_start       : float = SA_T_START,
    T_end         : float = SA_T_END,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    confidence_offset  : float = CONFIDENCE_OFFSET,
    base_seed     : int   = 42,
    verbose       : bool  = True,
) -> SAIterResult:
    """
    SA迭代消元 v1 — 基础版。
    
    每轮：
      1. 提取当前剩余子问题矩阵
      2. 运行 vote_rounds 次SA，收集投票
      3. 计算每个变量的置信度 conf = max(avg, 1-avg)
      4. 自适应阈值：threshold = max(consensus_threshold, median_conf + offset)
      5. conf ≥ threshold 的变量固定 → 消元
      6. 压缩图 → 下一轮
    
    自适应阈值（来自v3）：
      如果全局中位置信度 < consensus_threshold，说明本轮信号弱，
      适当提高阈值只固定最确定的变量，避免固定错误。
    
    参数:
      vote_rounds    : 每轮SA运行次数（v1固定=20）
      sa_steps_per_n : 每个变量分配的SA步数
      T_start/T_end  : 退火温度范围
      consensus_threshold: 基础置信度阈值（v3默认0.92）
      confidence_offset  : 自适应偏移量（v3默认0.12）
    """
    graph = QuboGraph.from_matrix(linear_orig, quadratic_orig)
    n_total = len(linear_orig)

    constant_term  = 0.0
    all_fixed      : Dict[int, int] = {}
    id_mapping     : Dict[int, int] = {vid: vid for vid in graph.nodes}
    round_records  : List[RoundRecord] = []
    energy_history : List[float] = []
    round_num      = 0
    t_start_total  = time.time()

    if verbose:
        print(f"\n{'='*60}")
        print(f"SA迭代消元 v1 (基础版)")
        print(f"  N={n_total}, vote_rounds={vote_rounds}")
        print(f"  SA: T={T_start}→{T_end}, steps=N*{sa_steps_per_n}")
        print(f"  阈值: base={consensus_threshold}, offset={confidence_offset}")
        print(f"{'='*60}")

    while graph.unfixed_count > 0:
        round_num += 1
        t_round_start = time.time()

        unfixed_ids = graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)

        # SA步数：随子问题规模自适应
        sa_steps = max(sa_steps_min, n_unfixed * sa_steps_per_n)

        if verbose:
            print(f"\n--- 第 {round_num} 轮 | 剩余: {n_unfixed} | SA步数: {sa_steps} ---")

        # 1. 提取子问题矩阵
        linear, quadratic, unfixed_ids_ordered = extract_graph_matrices(graph)

        # 2. SA投票
        vote_map = sa_vote_round(
            linear, quadratic, unfixed_ids_ordered,
            vote_rounds=vote_rounds,
            max_steps=sa_steps,
            T_start=T_start, T_end=T_end,
            base_seed=base_seed + round_num * 10000,
        )

        # 3. 计算置信度
        vote_stats = {}
        for vid, votes in vote_map.items():
            avg  = float(np.mean(votes))
            conf = max(avg, 1.0 - avg)
            val  = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}

        confs = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confs))
        mean_conf   = float(np.mean(confs))

        # 4. 自适应阈值（v3逻辑）
        if median_conf >= consensus_threshold:
            effective_threshold = consensus_threshold
        else:
            effective_threshold = min(1.0, max(consensus_threshold, median_conf + confidence_offset))

        # 5. 筛选可固定变量
        newly_fixed = [
            (vid, s["val"])
            for vid, s in vote_stats.items()
            if s["conf"] >= effective_threshold
        ]
        still_unfixed = [vid for vid, s in vote_stats.items()
                         if s["conf"] < effective_threshold]

        if verbose:
            print(f"  置信度: 均值={mean_conf:.3f}, 中位={median_conf:.3f}")
            print(f"  阈值={effective_threshold:.3f}  →  固定{len(newly_fixed)}  悬置{len(still_unfixed)}")

        # 6. 死锁检测：无变量收敛 → 强制分配
        deadlock_count = 0
        if not newly_fixed:
            deadlock_count = len(still_unfixed)
            if verbose:
                print(f"  [死锁] 强制分配 {deadlock_count} 个变量（取投票多数）")
            for vid in still_unfixed:
                val = vote_stats[vid]["val"]
                newly_fixed.append((vid, val))

        # 7. 固定 + 消元
        for vid, val in newly_fixed:
            node = graph.nodes[vid]
            node.fix(val)
            const_contrib = graph.eliminate_fixed(node)
            constant_term += const_contrib
            all_fixed[id_mapping.get(vid, vid)] = val

        # 8. 估计当前能量（已固定部分）
        energy_history.append(constant_term)

        # 9. 压缩图
        t_round = time.time() - t_round_start
        round_records.append(RoundRecord(
            round_num=round_num,
            n_remaining=n_unfixed,
            n_fixed_this=len(newly_fixed),
            n_deadlock=deadlock_count,
            median_conf=median_conf,
            threshold=effective_threshold,
            time_s=t_round,
            sa_steps=sa_steps,
            vote_rounds=vote_rounds,
        ))

        if verbose:
            print(f"  常数项累积: {constant_term:.4f}  耗时: {t_round:.2f}s")

        if graph.unfixed_count > 0:
            new_graph, old_to_new = graph.clone_unfixed()
            new_mapping = {
                new_vid: id_mapping.get(old_vid, old_vid)
                for old_vid, new_vid in old_to_new.items()
            }
            id_mapping = new_mapping
            graph = new_graph

    total_time = time.time() - t_start_total

    if verbose:
        print(f"\n{'='*60}")
        print(f"SA-v1 完成! {round_num}轮  总时间={total_time:.2f}s  常数项={constant_term:.4f}")
        print(f"{'='*60}")

    # 用原始矩阵计算最终能量
    result_bits = np.array([all_fixed.get(i, 0) for i in range(n_total)])
    # 统一单计口径：图/消元/SA 内部均按上三角（成对计一次），
    # 上报能量也按上三角，避免对称输入下二次项双计（argmin 与搜索目标不一致）。
    final_energy = float(result_bits @ np.triu(quadratic_orig, 1) @ result_bits + linear_orig @ result_bits)

    return SAIterResult(
        method="SA-v1-basic",
        fixed=all_fixed,
        constant_term=constant_term,
        total_energy=final_energy,
        total_time=total_time,
        round_records=round_records,
        energy_per_round=energy_history,
    )


# ═══════════════════════════════════════════════════════════
# 便捷调用
# ═══════════════════════════════════════════════════════════

def solve_with_sa_v1(
    linear: np.ndarray,
    quadratic: np.ndarray,
    verbose: bool = False,
    **kwargs
) -> Tuple[np.ndarray, float, SAIterResult]:
    """
    便捷包装器。
    
    返回: (bits[n], energy, result_obj)
    """
    n = len(linear)
    result = sa_iterative_v1(linear, quadratic, verbose=verbose, **kwargs)
    bits = np.array([result.fixed.get(i, 0) for i in range(n)])
    return bits, result.total_energy, result


if __name__ == "__main__":
    # 小规模测试
    import sys
    sys.path.insert(0, r'D:\玻色\合并退火')
    from experiment_large_ising import generate_random_ising, qubo_energy
    from qaoa_iterative_v3 import solve_bruteforce

    print("=== SA-v1 测试 (N=30) ===")
    linear, quadratic = generate_random_ising(30, density=0.2, seed=42)
    exact_bits, exact_e = solve_bruteforce(linear, quadratic)

    bits, energy, result = solve_with_sa_v1(linear, quadratic, verbose=True)
    print(f"\n  精确解: {exact_e:.4f}")
    print(f"  SA-v1:  {energy:.4f}  (差距: {energy - exact_e:.4f})")
    print(f"  轮数: {len(result.round_records)}, 总时间: {result.total_time:.2f}s")
