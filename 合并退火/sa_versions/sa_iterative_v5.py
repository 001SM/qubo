"""
SA迭代消元 v5 — 固定数量 + 高置信度 + 哈密顿指数变换

相比 v4 的核心改进：
  改进 A: 固定数量控制
    - 用户指定 max_iter（默认100）
    - 每次固定数量 = N_original / max_iter
    - 优先固定置信度最高的变量

  改进 B: 高置信度门槛（95%）
    - 只固定置信度 > 95% 的变量
    - 如果某轮没有变量达到95%，不强行固定（避免错误固定）

  改进 C: 连续 deadlock 处理
    - 如果连续2轮没有固定任何变量（变量难以区分）
    - 对哈密顿量做指数增强（boost_alpha *= 2）
    - 如果增强后还是不能固定，置信度门槛降低5%（×0.95）
    - 直到至少有一变量可固定为止

  改进 D: 迭代次数限制
    - 最多 max_iter 轮
    - 如果达到 max_iter 还有变量未固定，用贪心策略强制分配

作者: 57357 + AI
日期: 2026-06-19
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
    MIN_COAPPEAR, MAX_VOTE_ROUNDS,
)

from sa_iterative_v4 import (
    compute_sa_vote_rounds,
    BOOST_ALPHA_V4 as BOOST_ALPHA_V5,
    SA_STEPS_PER_N_V4 as SA_STEPS_PER_N_V5,
    SA_STEPS_MIN_V4 as SA_STEPS_MIN_V5,
    MIN_VOTE_ROUNDS,
    MAX_VOTE_ROUNDS_SA,
    VOTE_ROUNDS_SCALE,
    extract_graph_matrices,
    sa_vote_round,
    RoundRecord,
    SAIterResult,
    SA_T_START, SA_T_END,
)


# ══════════════════════════════════════════════════════════
# v5 配置
# ══════════════════════════════════════════════════════════

MAX_ITER_DEFAULT = 100          # 默认最大迭代次数
CONFIDENCE_THRESH_INIT = 0.95   # 初始置信度门槛（95%）
CONFIDENCE_REDUCE_FACTOR = 0.95 # 每次降低5%（乘以0.95）
BOOST_SCALE_ON_DEADLOCK = 2.0   # deadlock时boost_alpha放大倍数
MIN_CONFIDENCE_THRESH = 0.50    # 置信度门槛下限（防止无限降低）


# ══════════════════════════════════════════════════════════
# v5 主算法
# ══════════════════════════════════════════════════════════

def sa_iterative_v5(
    linear_orig   : np.ndarray,
    quadratic_orig: np.ndarray,
    max_iter      : int   = MAX_ITER_DEFAULT,
    n_fix_per_iter: Optional[int] = None,  # None=自动计算
    conf_thresh_init: float = CONFIDENCE_THRESH_INIT,
    boost_alpha   : float = BOOST_ALPHA_V5,
    sa_steps_per_n: int   = SA_STEPS_PER_N_V5,
    sa_steps_min  : int   = SA_STEPS_MIN_V5,
    T_start       : float = SA_T_START,
    T_end         : float = SA_T_END,
    vote_rounds   : Optional[int] = None,
    vote_scale    : float = VOTE_ROUNDS_SCALE,
    min_vote_rounds: int  = MIN_VOTE_ROUNDS,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    confidence_offset  : float = CONFIDENCE_OFFSET,
    adaptive_intensity: bool   = True,
    base_seed     : int   = 42,
    verbose       : bool  = True,
) -> SAIterResult:
    """
    SA迭代消元 v5 — 固定数量 + 高置信度 + 哈密顿指数变换

    参数（相比v4新增）:
      max_iter      : 最大迭代次数（默认100）
      n_fix_per_iter: 每次固定数量（None=自动计算=N_original/max_iter）
      conf_thresh_init: 初始置信度门槛（默认0.95=95%）
      conf_thresh_init: 初始置信度门槛（默认0.95=95%）

    核心改进:
      1. 每次最多固定 n_fix_per_iter 个变量（按置信度排序取top）
      2. 只固定置信度 >= conf_thresh 的变量
      3. 连续2轮0固定 → boost_alpha *= 2（哈密顿指数变换）
      4. 变换后还是0固定 → conf_thresh *= 0.95（降低5%），直到 > MIN_CONFIDENCE_THRESH
    """
    graph = QuboGraph.from_matrix(linear_orig, quadratic_orig)
    n_total = len(linear_orig)

    # 计算每次固定数量
    if n_fix_per_iter is None:
        n_fix_per_iter = max(1, n_total // max_iter)
    n_fix_per_iter = min(n_fix_per_iter, n_total)  # 防止超过总数

    constant_term  = 0.0
    all_fixed      : Dict[int, int] = {}
    id_mapping     : Dict[int, int] = {vid: vid for vid in graph.nodes}
    round_records  : List[RoundRecord] = []
    energy_history : List[float] = []
    round_num      = 0
    total_fixed    = 0

    # 动态状态
    conf_thresh      = conf_thresh_init
    boost_alpha_cur  = boost_alpha
    consecutive_zero = 0  # 连续0固定的轮数
    boost_applied    = False

    t_start_total = time.time()

    if verbose:
        print("\n" + "="*60)
        print("SA迭代消元 v5 (固定数量+高置信度+哈密顿变换)")
        print(f"  N={n_total}, max_iter={max_iter}")
        print(f"  n_fix_per_iter={n_fix_per_iter}, conf_thresh_init={conf_thresh_init}")
        print(f"  boost_alpha={boost_alpha}, vote_scale={vote_scale}")
        print(f"  SA: T={T_start}→{T_end}, steps=N*{sa_steps_per_n}")
        print("="*60)

    while graph.unfixed_count > 0 and round_num < max_iter:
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
            remaining_ratio = n_unfixed / n_total
            intensity = 1.0 + (1.0 - remaining_ratio)
            sa_steps = int(base_steps * intensity)
        else:
            sa_steps = base_steps

        if verbose:
            boost_str = f" [boost_alpha={boost_alpha_cur:.2f}]" if boost_applied else ""
            conf_str  = f" [conf={conf_thresh:.3f}]" if conf_thresh != conf_thresh_init else ""
            print(f"\n--- 第 {round_num}/{max_iter} 轮 | "
                  f"剩余: {n_unfixed} | "
                  f"SA步数: {sa_steps} | 投票: {effective_vote_rounds}次{boost_str}{conf_str} ---")

        # ── 1. 提取子问题矩阵 ──
        linear, quadratic, unfixed_ids_ordered = extract_graph_matrices(graph)

        # ── 2. 指数增强（使用当前boost_alpha） ──
        if boost_alpha_cur > 1e-12:
            boosted_linear, boosted_quad = boost_importance(
                linear, quadratic, alpha=boost_alpha_cur
            )
            if verbose and (round_num == 1 or boost_applied):
                scale_factor = np.mean(np.abs(boosted_linear) / (np.abs(linear) + 1e-12))
                print(f"  指数增强: alpha={boost_alpha_cur:.2f}, 平均放大倍数≈{scale_factor:.2f}x")
                boost_applied = False
        else:
            boosted_linear, boosted_quad = linear, quadratic

        # ── 3. SA投票 ──
        vote_map = sa_vote_round(
            linear, quadratic, unfixed_ids_ordered,
            vote_rounds=effective_vote_rounds,
            max_steps=sa_steps,
            T_start=T_start, T_end=T_end,
            base_seed=base_seed + round_num * 10000,
            boost_linear=boosted_linear if boost_alpha_cur > 1e-12 else None,
            boost_quad=boosted_quad if boost_alpha_cur > 1e-12 else None,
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

        # ── 5. 筛选可固定变量（置信度>=门槛） ──
        # 先按置信度排序，取top n_fix_per_iter
        sorted_vars = sorted(
            vote_stats.items(),
            key=lambda x: x[1]["conf"],
            reverse=True
        )

        # 只取置信度 >= conf_thresh 的，最多 n_fix_per_iter 个
        newly_fixed = []
        for vid, stats in sorted_vars:
            if stats["conf"] >= conf_thresh:
                newly_fixed.append((vid, stats["val"]))
                if len(newly_fixed) >= n_fix_per_iter:
                    break

        n_fixed_this = len(newly_fixed)

        if verbose:
            high_conf = sum(1 for s in vote_stats.values() if s["conf"] >= conf_thresh)
            print(f"  置信度: 均值={mean_conf:.3f}, 中位={median_conf:.3f}, 门槛={conf_thresh:.3f}")
            print(f"  可固定(>=门槛): {high_conf}/{n_unfixed}, 本轮固定: {n_fixed_this}/{n_fix_per_iter}")

        # ── 6. 死锁检测 + 哈密顿变换 + 置信度降低 ──
        if n_fixed_this == 0:
            consecutive_zero += 1
            if verbose:
                print(f"  [死锁] 连续{consecutive_zero}轮未固定变量")

            # 策略2（先判）: boost 已到上限（16x = 4次×2）仍无固定 → 降低门槛重试
            if boost_alpha_cur >= boost_alpha * 16:
                old_thresh = conf_thresh
                conf_thresh = max(MIN_CONFIDENCE_THRESH,
                                  conf_thresh * CONFIDENCE_REDUCE_FACTOR)
                if verbose and conf_thresh != old_thresh:
                    print(f"  [降低门槛] conf_thresh: {old_thresh:.3f} -> {conf_thresh:.3f}")
                # 重置boost，用降低后的门槛重试
                boost_alpha_cur = boost_alpha
                consecutive_zero = 0
                round_num -= 1  # 抵消开头的 +1，重新跑本轮
                continue

            # 策略1: 连续2轮0固定 → 指数增强重试（封顶16x，防溢出/死循环）
            if consecutive_zero >= 2:
                boost_alpha_cur = min(boost_alpha_cur * BOOST_SCALE_ON_DEADLOCK,
                                      boost_alpha * 16)
                boost_applied = True
                if verbose:
                    print(f"  [哈密顿变换] boost_alpha -> {boost_alpha_cur:.2f}")
                round_num -= 1  # 抵消开头的 +1
                continue

            # 如果只连续1次0固定，强行固定最可信的1个变量（防止死循环）
            if sorted_vars:
                vid = sorted_vars[0][0]
                val = sorted_vars[0][1]["val"]
                newly_fixed.append((vid, val))
                if verbose:
                    print(f"  [强制固定] 变量{vid} (conf={sorted_vars[0][1]['conf']:.3f})")
                n_fixed_this = 1

        else:
            # 成功固定了变量，重置状态
            consecutive_zero = 0
            boost_applied   = False
            # 恢复原始boost和置信度门槛
            boost_alpha_cur = boost_alpha
            conf_thresh     = conf_thresh_init

        # ── 7. 固定 + 消元 ──
        deadlock_count = 0
        if n_fixed_this == 0:
            # 最后手段：如果还是0固定，强制固定最可信的1个
            if sorted_vars:
                vid = sorted_vars[0][0]
                val = sorted_vars[0][1]["val"]
                newly_fixed.append((vid, val))
                n_fixed_this = 1
                deadlock_count = n_unfixed - 1
                if verbose:
                    print(f"  [最终手段] 强制固定变量{vid} (conf={sorted_vars[0][1]['conf']:.3f})")

        for vid, val in newly_fixed:
            node = graph.nodes[vid]
            node.fix(val)
            const_contrib = graph.eliminate_fixed(node)
            constant_term += const_contrib
            all_fixed[id_mapping.get(vid, vid)] = val
            total_fixed += 1

        energy_history.append(constant_term)

        # ── 8. 记录 + 压缩 ──
        t_round = time.time() - t_round_start
        round_records.append(RoundRecord(
            round_num=round_num,
            n_remaining=n_unfixed,
            n_fixed_this=n_fixed_this,
            n_deadlock=deadlock_count,
            median_conf=median_conf,
            threshold=conf_thresh,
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

    # ── max_iter 耗尽仍有未固定变量：按当前图对角线做贪心固定，避免静默置 0 ──
    while graph.unfixed_count > 0:
        unf = graph.get_unfixed_ids()
        vid = min(unf, key=lambda v: graph.nodes[v].diagonal)
        node = graph.nodes[vid]
        val = 1 if node.diagonal < 0 else 0
        node.fix(val)
        constant_term += graph.eliminate_fixed(node)
        all_fixed[id_mapping.get(vid, vid)] = val
        total_fixed += 1

    total_time = time.time() - t_start_total

    if verbose:
        print(f"\n{'='*60}")
        print(f"SA-v5 完成! {round_num}轮  总时间={total_time:.2f}s  常数项={constant_term:.4f}")
        print(f"  固定变量: {total_fixed}/{n_total}")
        print(f"{'='*60}")

    result_bits = np.array([all_fixed.get(i, 0) for i in range(n_total)])
    final_energy = float(result_bits @ np.triu(quadratic_orig, 1) @ result_bits + linear_orig @ result_bits)

    return SAIterResult(
        method="SA-v5-fixed_n+high_conf+hamilton_boost",
        fixed=all_fixed,
        constant_term=constant_term,
        total_energy=final_energy,
        total_time=total_time,
        round_records=round_records,
        energy_per_round=energy_history,
    )


# ══════════════════════════════════════════════════════════
# 便捷调用
# ══════════════════════════════════════════════════════════

def solve_with_sa_v5(
    linear   : np.ndarray,
    quadratic: np.ndarray,
    verbose  : bool = False,
    **kwargs
) -> Tuple[np.ndarray, float, SAIterResult]:
    """便捷包装器。返回 (bits[n], energy, result_obj)"""
    n = len(linear)
    result = sa_iterative_v5(linear, quadratic, verbose=verbose, **kwargs)
    bits = np.array([result.fixed.get(i, 0) for i in range(n)])
    return bits, result.total_energy, result


if __name__ == "__main__":
    import numpy as np

    # 快速测试
    N = 100
    np.random.seed(42)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.05:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.5

    print("测试 SA-v5...")
    t0 = time.time()
    s, e, res = solve_with_sa_v5(h, J, verbose=True, max_iter=20, conf_thresh_init=0.95)
    t1 = time.time() - t0
    print(f"\n结果: energy={e:.4f}, 时间={t1:.2f}s, 轮数={len(res.round_records)}")
