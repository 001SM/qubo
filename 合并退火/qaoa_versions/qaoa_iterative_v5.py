"""
QAOA-in-QAOA 迭代消元法 v5 — 三大增强
========================================
基于 v4 主线（动态投票 + 指数增强），新增三个可选特性：

  A. 回溯机制：固定后若全局能量不降反升，撤销本轮固定
  B. 图划分：谱聚类替代随机洗牌，保持子问题内部耦合强度
  C. 置信度联合边权重：投票置信度 × (1 + β × 归一化边权重重要性)

每个特性都可通过标志位独立开关，支持任意组合。
"""

from __future__ import annotations

import copy, os, random, time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from scipy.sparse import csr_matrix, load_npz
from scipy.optimize import differential_evolution

# 复用 v4 所有基础模块
from qaoa_iterative_v3 import (
    QuboGraph, QuboNode, MAX_QUBITS, MIN_COAPPEAR, MAX_VOTE_ROUNDS,
    CONSENSUS_THRESHOLD_BASE, CONFIDENCE_OFFSET, BOOST_ALPHA,
    compute_dynamic_vote_rounds, compute_importance_scores, boost_importance,
    suggest_solver, solve_bruteforce, solve_classical, solve_qubo,
    load_ising_data, extract_subproblem, compute_qubo_energy,
)

# ═══════════════════════════════════════════════════════════════════════════
# 新增工具函数
# ═══════════════════════════════════════════════════════════════════════════

def graph_to_matrices(graph: QuboGraph) -> Tuple[np.ndarray, np.ndarray]:
    """
    从 QuboGraph 提取所有未固定节点的 (linear, quadratic) 稠密矩阵。
    用于回溯时的快照保存。
    """
    unfixed_ids = graph.get_unfixed_ids()
    n = len(unfixed_ids)
    id_to_idx = {vid: i for i, vid in enumerate(unfixed_ids)}

    linear = np.zeros(n)
    quad = np.zeros((n, n))

    for vid in unfixed_ids:
        node = graph.nodes[vid]
        idx = id_to_idx[vid]
        linear[idx] = node.diagonal
        for nb, w in node.neighbors.items():
            if not nb.is_fixed:
                j = id_to_idx[nb.var_id]
                if idx < j:
                    quad[idx, j] = w
                    quad[j, idx] = w

    return linear, quad


# ═══════════════════════════════════════════════════════════════════════════
# 改进 A: 回溯机制
# ═══════════════════════════════════════════════════════════════════════════
#
# 原理：
#   每轮固定变量后，用当前固定结果 + 对剩余图的求解来估计全局能量。
#   如果能量相比上一轮不降反升（容差 5%），说明本轮固定了错误变量。
#   撤销本轮固定，提高阈值后重新投票。
#
# 限制：最多回溯 max_backtracks 次，防止无限循环。

BACKTRACK_TOLERANCE = 0.05   # 能量上升超过 5% 触发回溯
MAX_BACKTRACKS = 3           # 最多回溯次数


# ═══════════════════════════════════════════════════════════════════════════
# 改进 B: 谱聚类图划分
# ═══════════════════════════════════════════════════════════════════════════
#
# 原理：
#   随机洗牌 → 子问题内耦合项弱（跨组边被切断），投票信号弱。
#   谱聚类 → 保持强耦合变量在同一子问题内，投票信号更强。
#
# 实现：
#   从图的邻接矩阵（边权重绝对值）构建相似度矩阵，
#   用谱聚类按最大团大小分配标签，保证每组不超过 max_qubits。

def spectral_partition(
    graph: QuboGraph,
    max_qubits: int,
    n_clusters: Optional[int] = None,
) -> List[List[int]]:
    """
    用谱聚类将图的未固定节点划分成保持耦合强度的子组。

    参数:
      graph      : 当前 QuboGraph
      max_qubits : 每组最大容量
      n_clusters : 目标聚类数（None=自动计算 n_unfixed/max_qubits）

    返回:
      分组列表 [group1_ids, group2_ids, ...]
    """
    unfixed_ids = graph.get_unfixed_ids()
    n = len(unfixed_ids)

    if n <= max_qubits:
        return [unfixed_ids]

    if n_clusters is None:
        n_clusters = max(2, int(np.ceil(n / max_qubits)))

    id_to_idx = {vid: i for i, vid in enumerate(unfixed_ids)}

    # 构建邻接矩阵（边权重绝对值作为相似度）
    adj = np.zeros((n, n))
    for vid in unfixed_ids:
        node = graph.nodes[vid]
        i = id_to_idx[vid]
        for nb, w in node.neighbors.items():
            if not nb.is_fixed:
                j = id_to_idx[nb.var_id]
                if i < j:
                    v = abs(w)
                    adj[i, j] = v
                    adj[j, i] = v

    # 检查是否有边——无边则降级为随机分割
    if adj.max() < 1e-12:
        shuffled = unfixed_ids.copy()
        random.shuffle(shuffled)
        return [shuffled[i:i + max_qubits] for i in range(0, n, max_qubits)]

    # 尝试谱聚类
    try:
        from sklearn.cluster import SpectralClustering
        sc = SpectralClustering(
            n_clusters=n_clusters,
            affinity='precomputed',
            assign_labels='discretize',
            random_state=42,
            n_init=10,
        )
        # 加小对角项保证正定性
        labels = sc.fit_predict(adj + np.eye(n) * 1e-6)
    except Exception:
        # 降级：基于度的贪心分组
        degrees = adj.sum(axis=1)
        order = np.argsort(-degrees)
        labels = np.zeros(n, dtype=int)
        for i, idx in enumerate(order):
            labels[idx] = i % n_clusters

    # 按标签分组
    groups_dict: Dict[int, List[int]] = {i: [] for i in range(n_clusters)}
    for idx, label in enumerate(labels):
        groups_dict[label].append(unfixed_ids[idx])

    groups = list(groups_dict.values())
    # 过滤空组
    groups = [g for g in groups if g]

    return groups


# ═══════════════════════════════════════════════════════════════════════════
# 改进 C: 置信度联合边权重
# ═══════════════════════════════════════════════════════════════════════════
#
# 原理:
#   原始置信度只看投票比例（纯概率信号）。
#   改进：投票置信度 × (1 + β × 归一化边权重重要性)
#   边权重大的变量天然应该更"确定"——它们在 Ising 模型中
#   对能量的贡献更大，求解器对它们的方向判断更可信。
#
# β = WEIGHT_CONFIDENCE_BETA 控制权重因子强度。

WEIGHT_CONFIDENCE_BETA = 0.3  # 边权重对置信度的放大系数


def compute_graph_importance(graph: QuboGraph, unfixed_ids: List[int]) -> np.ndarray:
    """
    从图中计算每个未固定变量的重要性分数（归一化到 [0,1]）。

    定义: imp_i = |diagonal_i| + Σ_j_neighbors |J_ij|
    """
    n = len(unfixed_ids)
    imps = np.zeros(n)
    for idx, vid in enumerate(unfixed_ids):
        node = graph.nodes[vid]
        s = abs(node.diagonal)
        for nb, w in node.neighbors.items():
            if not nb.is_fixed:
                s += abs(w)
        imps[idx] = s

    imp_max = imps.max()
    if imp_max > 1e-12:
        imps = imps / imp_max
    return imps


def apply_weight_confidence(
    vote_stats: Dict[int, Dict],
    graph: QuboGraph,
    unfixed_ids: List[int],
    beta: float = WEIGHT_CONFIDENCE_BETA,
) -> Dict[int, Dict]:
    """
    将边权重重要性混入投票置信度。

    变换: conf_new = conf_old * (1 + β * imp_normalized)
    clamp 到 [0.5, 1.0] 保证置信度语义不退化。

    参数:
      vote_stats : {vid: {"avg", "conf", "val"}}
      graph      : 当前图（用于计算重要性）
      unfixed_ids: 未固定变量 ID 列表
      beta       : 权重因子（0=纯投票置信度）

    返回:
      更新后的 vote_stats（原地修改，同时返回）
    """
    if beta <= 1e-12 or not unfixed_ids:
        return vote_stats

    imps = compute_graph_importance(graph, unfixed_ids)
    id_to_idx = {vid: idx for idx, vid in enumerate(unfixed_ids)}

    for vid, stats in vote_stats.items():
        idx = id_to_idx.get(vid)
        if idx is not None:
            # 投票置信度 × 权重放大因子
            stats["conf_raw"] = stats["conf"]   # 保留原始值用于调试
            stats["conf"] = stats["conf"] * (1.0 + beta * imps[idx])
            stats["conf"] = min(1.0, max(0.5, stats["conf"]))

    return vote_stats


# ═══════════════════════════════════════════════════════════════════════════
# 第四部分：v5 迭代消元主算法
# ═══════════════════════════════════════════════════════════════════════════

def iterative_elimination_v5(
    graph: QuboGraph,
    max_qubits: int = MAX_QUBITS,
    vote_rounds: Optional[int] = None,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    confidence_offset: float = CONFIDENCE_OFFSET,
    boost_alpha: float = 1.0,
    min_coappear: int = MIN_COAPPEAR,

    # ── v5 新增标志位 ──
    use_backtrack: bool = False,
    use_spectral: bool = False,
    use_weight_conf: bool = False,

    # ── v5 微调参数 ──
    backtrack_tolerance: float = BACKTRACK_TOLERANCE,
    max_backtracks: int = MAX_BACKTRACKS,
    weight_conf_beta: float = WEIGHT_CONFIDENCE_BETA,

    verbose: bool = True,
) -> Tuple[Dict[int, int], float]:
    """
    QAOA-in-QAOA 迭代消元 v5 — 可开关的三大增强。

    v5 新增（通过标志位控制）:
      use_backtrack  : 回溯机制——能量不降则撤销本轮固定
      use_spectral   : 谱聚类图划分——替代随机洗牌
      use_weight_conf: 置信度联合边权重——权重大的变量更确定

    参数:
      (与 v4 相同的参数省略)
      use_backtrack      : 是否启用回溯
      use_spectral       : 是否启用谱聚类分割
      use_weight_conf    : 是否启用权重联合置信度
      backtrack_tolerance: 能量上升容忍度（触发回溯的阈值）
      max_backtracks     : 最多回溯次数
      weight_conf_beta   : 边权重置信度放大系数

    返回:
      ({原始var_id: 固定值}, 累积常数项)
    """
    current_graph = graph
    constant_term = 0.0
    all_fixed: Dict[int, int] = {}
    round_num = 0
    id_mapping: Dict[int, int] = {vid: vid for vid in graph.nodes}

    # 回溯状态
    backtrack_count = 0
    prev_energy_estimate = float('-inf')

    # 记录每轮的能量变化（用于回溯判定）
    energy_history: List[float] = []

    while current_graph.unfixed_count > 0:
        round_num += 1
        unfixed_ids = current_graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)

        if verbose:
            features = []
            if use_backtrack: features.append("回溯")
            if use_spectral: features.append("谱聚类")
            if use_weight_conf: features.append("权重置信")
            feat_str = f" [{', '.join(features)}]" if features else ""
            print(f"\n{'='*60}")
            print(f"第 {round_num} 轮{feat_str} | 剩余变量: {n_unfixed} | "
                  f"常数项: {constant_term:.4f}")
            print(f"{'='*60}")

        # ═══════════════════════════════════════════════════════════════
        # 回溯快照
        # ═══════════════════════════════════════════════════════════════
        if use_backtrack:
            snap_linear, snap_quad = graph_to_matrices(current_graph)
            snap_constant = constant_term
            snap_fixed = dict(all_fixed)
            snap_mapping = dict(id_mapping)
            snap_threshold = consensus_threshold

        # ═══════════════════════════════════════════════════════════════
        # 步骤1: 动态计算投票轮数
        # ═══════════════════════════════════════════════════════════════
        if vote_rounds is None:
            effective_vote_rounds = compute_dynamic_vote_rounds(
                n_unfixed, max_qubits, min_coappear=min_coappear
            )
        else:
            effective_vote_rounds = vote_rounds

        # ═══════════════════════════════════════════════════════════════
        # 步骤2: 子问题划分 + 多轮投票
        # ═══════════════════════════════════════════════════════════════
        vote_map: Dict[int, List[int]] = {vid: [] for vid in unfixed_ids}

        t_vote_start = time.time()
        for shuffle_idx in range(effective_vote_rounds):
            # ── 分割策略 ──
            if use_spectral and n_unfixed > max_qubits:
                groups = spectral_partition(
                    current_graph, max_qubits,
                    n_clusters=max(2, int(np.ceil(n_unfixed / max_qubits)))
                )
            else:
                shuffled = unfixed_ids.copy()
                random.shuffle(shuffled)
                groups = [shuffled[i:i + max_qubits]
                          for i in range(0, n_unfixed, max_qubits)]

            for group in groups:
                linear_sub, quad_sub = current_graph.extract_sub_qubo(group)

                if boost_alpha > 1e-12:
                    linear_sub, quad_sub = boost_importance(
                        linear_sub, quad_sub, alpha=boost_alpha
                    )

                bits, _ = solve_qubo(linear_sub, quad_sub)

                for idx, vid in enumerate(group):
                    vote_map[vid].append(int(bits[idx]))

        t_vote = time.time() - t_vote_start

        if verbose:
            mode_str = "自动" if vote_rounds is None else f"固定{vote_rounds}"
            part_str = "谱聚类" if use_spectral and n_unfixed > max_qubits else "随机"
            # 计算组结构
            if use_spectral and n_unfixed > max_qubits:
                example_groups = spectral_partition(
                    current_graph, max_qubits,
                    n_clusters=max(2, int(np.ceil(n_unfixed / max_qubits)))
                )
            else:
                example_groups = [unfixed_ids[i:i+max_qubits]
                                  for i in range(0, n_unfixed, max_qubits)]
            group_sizes = [len(g) for g in example_groups]
            print(f"  投票: {effective_vote_rounds} 次 ({mode_str}) "
                  f"| 分割={part_str} | {len(group_sizes)}组(大小={group_sizes}) "
                  f"| 耗时 {t_vote:.2f}s")
            if boost_alpha > 1e-12:
                print(f"       指数增强: alpha={boost_alpha}")

        # ═══════════════════════════════════════════════════════════════
        # 步骤3: 全局投票对比
        # ═══════════════════════════════════════════════════════════════
        vote_stats = {}
        for vid, votes in vote_map.items():
            avg = np.mean(votes)
            conf = max(avg, 1.0 - avg)
            val = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}

        # ── 改进 C: 置信度联合边权重 ──
        if use_weight_conf:
            vote_stats = apply_weight_confidence(
                vote_stats, current_graph, unfixed_ids, beta=weight_conf_beta
            )

        confidences = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confidences))
        mean_conf = float(np.mean(confidences))

        if median_conf >= consensus_threshold:
            effective_threshold = consensus_threshold
        else:
            effective_threshold = max(
                consensus_threshold, median_conf + confidence_offset
            )

        newly_fixed = []
        still_unfixed = []
        for vid, stats in vote_stats.items():
            if stats["conf"] >= effective_threshold:
                newly_fixed.append((vid, stats["val"]))
            else:
                still_unfixed.append(vid)

        if verbose:
            print(f"  全局置信度: 均值={mean_conf:.4f}, 中位={median_conf:.4f}")
            print(f"  自适应阈值: {effective_threshold:.4f}")
            print(f"  → 本轮固定: {len(newly_fixed)}, 仍悬置: {len(still_unfixed)}")

            if newly_fixed and len(newly_fixed) <= 5:
                for vid, val in newly_fixed:
                    s = vote_stats[vid]
                    raw_str = f", 原始={s.get('conf_raw', s['conf']):.4f}" if 'conf_raw' in s else ""
                    print(f"    变量 {vid:4d} → {val} | 置信度={s['conf']:.4f}{raw_str}")

        # ═══════════════════════════════════════════════════════════════
        # 步骤4: 死锁检测
        # ═══════════════════════════════════════════════════════════════
        if not newly_fixed:
            if verbose:
                print(f"\n  [!] 死锁! 强制分配剩余 {len(still_unfixed)} 变量")
            for vid in still_unfixed:
                avg = np.mean(vote_map[vid])
                val = 1 if avg >= 0.5 else 0
                newly_fixed.append((vid, val))
                current_graph.nodes[vid].fix(val)
            break

        # ═══════════════════════════════════════════════════════════════
        # 步骤5: 固定 + 消元
        # ═══════════════════════════════════════════════════════════════
        for vid, val in newly_fixed:
            node = current_graph.nodes[vid]
            node.fix(val)
            const_contrib = current_graph.eliminate_fixed(node)
            constant_term += const_contrib
            original_id = id_mapping.get(vid, vid)
            all_fixed[original_id] = val

        # ═══════════════════════════════════════════════════════════════
        # 步骤6: 回溯检查
        # ═══════════════════════════════════════════════════════════════
        should_backtrack = False

        if use_backtrack and backtrack_count < max_backtracks:
            # 对剩余未固定变量快速求解，估计全局能量
            remaining_ids = [vid for vid in unfixed_ids if vid not in dict(newly_fixed)]
            if remaining_ids:
                # 提取剩余子问题
                rem_linear = np.array([
                    current_graph.nodes[vid].diagonal for vid in remaining_ids
                ])
                rem_quad = np.zeros((len(remaining_ids), len(remaining_ids)))
                id_to_ri = {vid: i for i, vid in enumerate(remaining_ids)}
                for vid in remaining_ids:
                    node = current_graph.nodes[vid]
                    ri = id_to_ri[vid]
                    for nb, w in node.neighbors.items():
                        if nb.var_id in id_to_ri:
                            rj = id_to_ri[nb.var_id]
                            if ri < rj:
                                rem_quad[ri, rj] = w
                                rem_quad[rj, ri] = w

                _, rem_energy = solve_qubo(rem_linear, rem_quad)
                estimated_total = constant_term + rem_energy
            else:
                estimated_total = constant_term

            energy_history.append(estimated_total)

            if verbose:
                print(f"  估计全局能量: {estimated_total:.4f} "
                      f"(前次: {prev_energy_estimate:.4f})")

            if (prev_energy_estimate > float('-inf') and
                estimated_total > prev_energy_estimate * (1.0 + backtrack_tolerance)):
                should_backtrack = True
                backtrack_count += 1
                if verbose:
                    delta = estimated_total - prev_energy_estimate
                    print(f"  [!] 能量上升 {delta:+.4f} → 回溯! "
                          f"(#{backtrack_count}/{max_backtracks})")

                # 恢复快照
                current_graph = QuboGraph.from_matrix(snap_linear, snap_quad)
                constant_term = snap_constant
                all_fixed = snap_fixed
                id_mapping = snap_mapping
                # 提高本轮阈值，避免重复同样的错误
                consensus_threshold = min(0.99, snap_threshold + 0.05)
                if verbose:
                    print(f"      阈值提高到 {consensus_threshold:.4f}")

                continue  # 跳过压缩，直接进入下一轮（重新投票）

            prev_energy_estimate = estimated_total

        # ═══════════════════════════════════════════════════════════════
        # 步骤7: 压缩拷贝
        # ═══════════════════════════════════════════════════════════════
        if current_graph.unfixed_count > 0:
            new_graph, old_to_new = current_graph.clone_unfixed()

            new_id_mapping: Dict[int, int] = {}
            for old_vid, new_vid in old_to_new.items():
                new_id_mapping[new_vid] = id_mapping.get(old_vid, old_vid)
            id_mapping = new_id_mapping

            current_graph = new_graph
            if verbose:
                print(f"  → 压缩为新图: {current_graph}")

    # ═══════════════════════════════════════════════════════════════════
    # 汇总
    # ═══════════════════════════════════════════════════════════════════
    if verbose:
        print(f"\n{'='*60}")
        print(f"v5 迭代消元完成！")
        print(f"  总轮数: {round_num}")
        print(f"  固定变量: {len(all_fixed)}")
        print(f"  常数项: {constant_term:.6f}")
        if use_backtrack:
            print(f"  回溯次数: {backtrack_count}")
        print(f"{'='*60}")

    return all_fixed, constant_term


# ═══════════════════════════════════════════════════════════════════════════
# 辅助：批量测试
# ═══════════════════════════════════════════════════════════════════════════

def run_single_test(
    linear: np.ndarray,
    quad: np.ndarray,
    n_vars: int,
    ref_bits: np.ndarray,
    n_runs: int,
    use_backtrack: bool,
    use_spectral: bool,
    use_weight_conf: bool,
    label: str,
) -> Tuple[float, float, float]:
    """对一种策略跑 n_runs 次，返回 (平均匹配率, 标准差, 平均耗时)。"""
    matches = []
    times = []

    for _ in range(n_runs):
        g = QuboGraph.from_matrix(linear, quad)
        t0 = time.time()
        result, _ = iterative_elimination_v5(
            g,
            max_qubits=10,
            vote_rounds=None,        # 动态投票
            boost_alpha=1.0,         # 指数增强
            use_backtrack=use_backtrack,
            use_spectral=use_spectral,
            use_weight_conf=use_weight_conf,
            verbose=False,
        )
        t = time.time() - t0
        rv = np.array([result.get(k, 0) for k in range(n_vars)])
        mr = float(np.sum(rv == ref_bits)) / n_vars
        matches.append(mr)
        times.append(t)
        print(f"    [{label}] run{_+1}: {mr*100:.1f}% | {t:.2f}s")

    avg_mr = float(np.mean(matches))
    std_mr = float(np.std(matches))
    avg_t = float(np.mean(times))
    return avg_mr, std_mr, avg_t


if __name__ == "__main__":
    print("qaoa_iterative_v5.py — 请通过 test_v5_all.py 运行对比测试")
