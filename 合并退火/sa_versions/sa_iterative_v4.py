"""
SA迭代消元 v4 — 指数增强 + 动态采样
=====================================
在 v1 基础上，移植 QAOA-v4 的两个核心改进到SA框架：

改进 A: 指数系数增强 (boost_alpha)
  - QAOA-v4 用 exp(alpha * importance) 放大高权重变量的系数
  - 对SA同样有效：让能量景观更"陡峭"，SA更容易commit到明确的0/1
  - 变换: h_i' = h_i * exp(alpha * imp_i)
          J_ij' = J_ij * exp(alpha * (imp_i + imp_j) / 2)

改进 B: 动态采样轮数
  - QAOA-v4 用 compute_dynamic_vote_rounds(N, max_qubits, min_coappear)
  - SA中：每对变量总是"共现"（SA在全图运行），所以公式退化为
    直接保证最小统计稳定性: vote_rounds = max(MIN_ROUNDS, sqrt(N))
  - 更大的N需要更多SA运行才能得到稳定的投票分布
    原因: N大时每个变量的投票受到更多邻居干扰，方差更大

改进 C: 自适应SA强度（v4新增）
  - 早期轮次(N大): 快速SA（步数少），快速探索
  - 后期轮次(N小): 精细SA（步数多），精确求解
  - 逻辑: steps = base_steps_per_n * N * intensity_factor
    其中 intensity_factor = 1 + (1 - N/N_original)（后期加强）

设计思路（为什么v4比v1好）：
  - v1: 固定20轮，N=500时全图有500个变量，20次SA可能还不够统计稳定
  - v4: 动态计算，N=500时跑~50次，N=50时跑20次，更合理
  - v1: 无boost，SA在平坦能量景观中随机游走，各次结果差异大
  - v4: boost后景观更陡，SA收敛更快，不同随机种子给出相似答案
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
    compute_importance_scores, boost_importance,
    compute_dynamic_vote_rounds, MIN_COAPPEAR, MAX_VOTE_ROUNDS,
)

from sa_iterative_v1 import (
    _make_neighbor_list, _run_sa_single,
    extract_graph_matrices, sa_vote_round,
    RoundRecord, SAIterResult, SA_T_START, SA_T_END,
)


# ═══════════════════════════════════════════════════════════
# v4 配置
# ═══════════════════════════════════════════════════════════

BOOST_ALPHA_V4     = 1.0    # 指数增强强度（0=不增强，1=标准增强）
SA_STEPS_PER_N_V4  = 150    # 基础步数/变量（比v1的100更多，抵消boost后的复杂性）
SA_STEPS_MIN_V4    = 8000   # 最少步数
MIN_VOTE_ROUNDS    = 15     # 最少投票轮数（即使N很小也至少跑这么多次）
MAX_VOTE_ROUNDS_SA = 20     # 最多投票轮数（改小，提速5倍）

# 动态采样公式（SA版）：vote_rounds = clamp(sqrt(N) * K, min, max)
# K 是比例系数，根据统计稳定性需要调整
VOTE_ROUNDS_SCALE  = 3.0    # vote_rounds ≈ sqrt(N) * 3


# ═══════════════════════════════════════════════════════════
# 动态采样：SA版（比QAOA版简化）
# ═══════════════════════════════════════════════════════════

def compute_sa_vote_rounds(
    n_unfixed : int,
    scale     : float = VOTE_ROUNDS_SCALE,
    min_rounds: int   = MIN_VOTE_ROUNDS,
    max_rounds: int   = MAX_VOTE_ROUNDS_SA,
) -> int:
    """
    计算SA版动态投票轮数。
    
    原理：
      SA在全图运行，不需要"共现次数"。
      但投票方差随N增大而增大，需要更多次SA运行平均。
      经验公式: rounds ≈ sqrt(N) * scale
      
      N=20:   sqrt(20)*3 ≈ 13 → clamp到 15（最小）
      N=100:  sqrt(100)*3 = 30
      N=500:  sqrt(500)*3 ≈ 67
      N=1000: sqrt(1000)*3 ≈ 95 → clamp到 100（最大）
    
    参数:
      n_unfixed : 当前未固定变量数
      scale     : 比例系数（控制每次N翻4倍时rounds翻2倍）
      min_rounds: 最小轮数（统计下界）
      max_rounds: 最大轮数（计算预算上界）
    
    返回:
      推荐的SA运行次数
    """
    if n_unfixed <= 1:
        return min_rounds
    rounds = int(np.ceil(np.sqrt(n_unfixed) * scale))
    return max(min_rounds, min(rounds, max_rounds))


# ═══════════════════════════════════════════════════════════
# v4 主算法
# ═══════════════════════════════════════════════════════════

def sa_iterative_v4(
    linear_orig   : np.ndarray,
    quadratic_orig: np.ndarray,
    boost_alpha   : float = BOOST_ALPHA_V4,
    sa_steps_per_n: int   = SA_STEPS_PER_N_V4,
    sa_steps_min  : int   = SA_STEPS_MIN_V4,
    T_start       : float = SA_T_START,
    T_end         : float = SA_T_END,
    vote_rounds   : Optional[int] = None,    # None=动态计算
    vote_scale    : float = VOTE_ROUNDS_SCALE,
    min_vote_rounds: int  = MIN_VOTE_ROUNDS,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    confidence_offset  : float = CONFIDENCE_OFFSET,
    adaptive_intensity: bool   = True,       # 是否启用后期加强SA
    base_seed     : int   = 42,
    verbose       : bool  = True,
) -> SAIterResult:
    """
    SA迭代消元 v4 — 指数增强 + 动态采样。
    
    三个核心增强（相比v1）：
    
    1. 指数系数增强 (boost_alpha > 0)
       - 对当前子问题矩阵应用 boost_importance()
       - SA看到的是增强后的问题（更陡的景观）
       - 投票时记录的是增强后问题的解（一样的bit，因为增强不改变最优解位置）
       
    2. 动态投票轮数
       - vote_rounds = max(min_rounds, sqrt(N_remaining) * scale)
       - N大时多跑几次，N小时不需要太多
       
    3. 自适应SA强度（adaptive_intensity）
       - 早期: N大，用少步数快速获取大量投票样本
       - 后期: N小，用多步数精确求解剩余子问题
       - steps_this_round = base_steps * (1 + (1 - n_unfixed/n_total))
    
    参数:
      boost_alpha     : 指数增强强度（0=禁用，1=标准，2=激进）
      vote_rounds     : None=动态计算，整数=固定轮数
      adaptive_intensity: 是否随轮次加强SA步数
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
        mode_str = "动态" if vote_rounds is None else f"固定{vote_rounds}"
        print(f"\n{'='*60}")
        print(f"SA迭代消元 v4 (指数增强+动态采样)")
        print(f"  N={n_total}, boost_alpha={boost_alpha}")
        print(f"  投票: {mode_str}  adaptive_intensity={adaptive_intensity}")
        print(f"  SA: T={T_start}→{T_end}, base_steps=N*{sa_steps_per_n}")
        print(f"  阈值: base={consensus_threshold}, offset={confidence_offset}")
        print(f"{'='*60}")

    while graph.unfixed_count > 0:
        round_num += 1
        t_round_start = time.time()

        unfixed_ids = graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)

        # ── 动态计算投票轮数 ──
        if vote_rounds is None:
            effective_vote_rounds = compute_sa_vote_rounds(
                n_unfixed, scale=vote_scale, min_rounds=min_vote_rounds
            )
        else:
            effective_vote_rounds = vote_rounds

        # ── 自适应SA步数 ──
        base_steps = max(sa_steps_min, n_unfixed * sa_steps_per_n)
        if adaptive_intensity and n_total > 0:
            # 随剩余变量减少，逐渐加强SA精度
            remaining_ratio = n_unfixed / n_total
            intensity = 1.0 + (1.0 - remaining_ratio)  # 1.0 → 2.0
            sa_steps = int(base_steps * intensity)
        else:
            sa_steps = base_steps

        if verbose:
            print(f"\n--- 第 {round_num} 轮 | 剩余: {n_unfixed} | "
                  f"SA步数: {sa_steps} | 投票: {effective_vote_rounds}次 ---")

        # ── 1. 提取子问题矩阵 ──
        linear, quadratic, unfixed_ids_ordered = extract_graph_matrices(graph)

        # ── 2. 指数增强 ──
        if boost_alpha > 1e-12:
            boosted_linear, boosted_quad = boost_importance(
                linear, quadratic, alpha=boost_alpha
            )
            if verbose and round_num == 1:
                scale_factor = np.mean(np.abs(boosted_linear) / (np.abs(linear) + 1e-12))
                print(f"  指数增强: alpha={boost_alpha}, 平均放大倍数≈{scale_factor:.2f}x")
        else:
            boosted_linear, boosted_quad = linear, quadratic

        # ── 3. SA投票 ──
        vote_map = sa_vote_round(
            linear, quadratic, unfixed_ids_ordered,
            vote_rounds=effective_vote_rounds,
            max_steps=sa_steps,
            T_start=T_start, T_end=T_end,
            base_seed=base_seed + round_num * 10000,
            boost_linear=boosted_linear if boost_alpha > 1e-12 else None,
            boost_quad=boosted_quad if boost_alpha > 1e-12 else None,
        )

        # ── 4. 计算置信度 ──
        vote_stats = {}
        for vid, votes in vote_map.items():
            avg  = float(np.mean(votes))
            conf = max(avg, 1.0 - avg)
            val  = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}

        confs = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confs))
        mean_conf   = float(np.mean(confs))

        # ── 5. 自适应阈值 ──
        if median_conf >= consensus_threshold:
            effective_threshold = consensus_threshold
        else:
            effective_threshold = min(1.0, max(consensus_threshold, median_conf + confidence_offset))

        # ── 6. 筛选可固定变量 ──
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
            # 显示置信度分布
            high_conf = (confs >= effective_threshold).sum()
            print(f"  分布: conf≥{effective_threshold:.2f}: {high_conf}/{n_unfixed}")

        # ── 7. 死锁检测 ──
        deadlock_count = 0
        if not newly_fixed:
            deadlock_count = len(still_unfixed)
            if verbose:
                print(f"  [死锁] 强制分配 {deadlock_count} 个变量")
            for vid in still_unfixed:
                val = vote_stats[vid]["val"]
                newly_fixed.append((vid, val))

        # ── 8. 固定 + 消元 ──
        for vid, val in newly_fixed:
            node = graph.nodes[vid]
            node.fix(val)
            const_contrib = graph.eliminate_fixed(node)
            constant_term += const_contrib
            all_fixed[id_mapping.get(vid, vid)] = val

        energy_history.append(constant_term)

        # ── 9. 记录 + 压缩 ──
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
            vote_rounds=effective_vote_rounds,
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
        print(f"SA-v4 完成! {round_num}轮  总时间={total_time:.2f}s  常数项={constant_term:.4f}")
        print(f"{'='*60}")

    result_bits = np.array([all_fixed.get(i, 0) for i in range(n_total)])
    final_energy = float(result_bits @ np.triu(quadratic_orig, 1) @ result_bits + linear_orig @ result_bits)

    return SAIterResult(
        method="SA-v4-boost+dynamic",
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

def solve_with_sa_v4(
    linear   : np.ndarray,
    quadratic: np.ndarray,
    verbose  : bool = False,
    **kwargs
) -> Tuple[np.ndarray, float, SAIterResult]:
    """便捷包装器。返回 (bits[n], energy, result_obj)"""
    n = len(linear)
    result = sa_iterative_v4(linear, quadratic, verbose=verbose, **kwargs)
    bits = np.array([result.fixed.get(i, 0) for i in range(n)])
    return bits, result.total_energy, result


if __name__ == "__main__":
    import sys
    sys.path.insert(0, r'D:\玻色\合并退火')
    sys.path.insert(0, r'D:\玻色\合并退火\experiments')
    from experiment_large_ising import generate_random_ising
    from qaoa_iterative_v3 import solve_bruteforce

    print("=== SA-v4 测试 (N=30) ===")
    linear, quadratic = generate_random_ising(30, density=0.2, seed=42)
    exact_bits, exact_e = solve_bruteforce(linear, quadratic)

    bits, energy, result = solve_with_sa_v4(linear, quadratic, verbose=True)
    print(f"\n  精确解: {exact_e:.4f}")
    print(f"  SA-v4:  {energy:.4f}  (差距: {energy - exact_e:.4f})")
    print(f"  轮数: {len(result.round_records)}, 总时间: {result.total_time:.2f}s")
