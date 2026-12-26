"""
大规模 Ising 模型对比实验
=========================
QAOA迭代消元 vs 模拟退火(SA) vs D-Wave(估算)

数据收集：
  - 每轮收敛数据（剩余变量、不稳定比例、置信度分布）
  - 能量 vs 轮次收敛曲线
  - 三种方法的时间/准确率对比

输出：
  - D:\中间产物\ising_experiment_data.npz  （原始数据）
  - D:\中间产物\ising_comparison_report.png （对比图表）
"""

from __future__ import annotations

import os, sys, json, time, random, pickle
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

sys.path.insert(0, r'D:\玻色\合并退火')
from qaoa_iterative_v3 import (
    QuboGraph, iterative_elimination, solve_bruteforce,
    compute_dynamic_vote_rounds, MAX_QUBITS, CONSENSUS_THRESHOLD_BASE
)

OUTPUT_DIR = r'D:\中间产物'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════
# 1. 问题生成：随机稀疏 Ising 模型
# ═══════════════════════════════════════════════════════

def generate_random_ising(
    n_vars: int,
    density: float = 0.03,
    seed: int = 42,
    h_scale: float = 1.0,
    J_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成随机稀疏 Ising 模型。

    参数:
      n_vars  : 变量数
      density : 边密度（0~1），默认3%
      seed    : 随机种子
      h_scale : 线性项系数缩放
      J_scale : 耦合项系数缩放

    返回:
      (linear[n], quadratic[n×n])
    """
    rng = np.random.RandomState(seed)
    linear = rng.randn(n_vars) * h_scale
    quadratic = np.zeros((n_vars, n_vars))

    # 生成上三角随机边
    n_edges = int(n_vars * (n_vars - 1) / 2 * density)
    # 随机选边
    all_pairs = []
    step = max(1, n_vars * (n_vars - 1) // 2 // n_edges // 2)
    count = 0
    while count < n_edges:
        i = rng.randint(0, n_vars)
        j = rng.randint(0, n_vars)
        if i < j and abs(quadratic[i, j]) < 1e-12:
            w = rng.randn() * J_scale
            quadratic[i, j] = w
            quadratic[j, i] = w
            count += 1

    return linear, quadratic


def qubo_energy(bits: np.ndarray, linear: np.ndarray, quadratic: np.ndarray) -> float:
    """计算 QUBO 能量: x^T Q x + h^T x"""
    return float(bits @ quadratic @ bits + linear @ bits)


# ═══════════════════════════════════════════════════════
# 2. 模拟退火（经典对比算法）
# ═══════════════════════════════════════════════════════

@dataclass
class SAResult:
    """模拟退火结果"""
    best_bits: np.ndarray
    best_energy: float
    energy_history: List[float]
    time_total: float
    n_steps: int


def simulated_annealing(
    linear: np.ndarray,
    quadratic: np.ndarray,
    T_start: float = 10.0,
    T_end: float = 0.001,
    cooling_rate: float = 0.9995,
    steps_per_temp: int = 1,
    max_steps: int = 500000,
    seed: int = 42,
    verbose: bool = False,
) -> SAResult:
    """
    经典模拟退火求解 Ising/QUBO。

    参数:
      linear, quadratic : QUBO 系数
      T_start, T_end    : 起始/终止温度
      cooling_rate      : 冷却率（0~1）
      steps_per_temp    : 每温度步尝试次数
      max_steps         : 最大总步数
      seed              : 随机种子
    """
    rng = np.random.RandomState(seed)
    n = len(linear)

    # 初始解：随机
    current_bits = rng.randint(0, 2, n).astype(int)
    current_energy = qubo_energy(current_bits, linear, quadratic)
    best_bits = current_bits.copy()
    best_energy = current_energy

    energy_history = []
    T = T_start
    step = 0
    t0 = time.time()

    while T > T_end and step < max_steps:
        for _ in range(steps_per_temp):
            step += 1
            if step > max_steps:
                break

            # 随机翻转一个变量
            flip_idx = rng.randint(0, n)
            new_bits = current_bits.copy()
            new_bits[flip_idx] = 1 - new_bits[flip_idx]

            # 高效计算能量差
            delta = 0.0
            # 线性项变化
            delta += linear[flip_idx] * (new_bits[flip_idx] - current_bits[flip_idx])
            # 二次项变化
            diff = new_bits[flip_idx] - current_bits[flip_idx]
            for j in range(n):
                if j != flip_idx:
                    # x^T Q x 中每对边 (k,j) 与 (j,k) 各计一次，Δ 需乘 2
                    delta += 2 * diff * quadratic[flip_idx, j] * current_bits[j]

            # Metropolis 准则
            if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-12)):
                current_bits = new_bits
                current_energy += delta

                if current_energy < best_energy:
                    best_energy = current_energy
                    best_bits = current_bits.copy()

        # 记录能量
        if step % 1000 == 0:
            energy_history.append(best_energy)

        T *= cooling_rate

    # 确保最后一步记录
    energy_history.append(best_energy)
    t_total = time.time() - t0

    if verbose:
        print(f"  [SA] {step} 步, T={T:.6f}, best_E={best_energy:.6f}, 耗时={t_total:.2f}s")

    return SAResult(
        best_bits=best_bits,
        best_energy=best_energy,
        energy_history=energy_history,
        time_total=t_total,
        n_steps=step,
    )


# ═══════════════════════════════════════════════════════
# 3. D-Wave 时间估算
# ═══════════════════════════════════════════════════════

@dataclass
class DWaveEstimate:
    """D-Wave 时间估算"""
    n_physical_qubits_per_sub: int   # 每个子问题所需物理qubit数
    embedding_time_ms: float          # 嵌入时间
    annealing_time_us: float          # 单次退火时间
    readout_time_us: float            # 读出时间
    num_reads: int                    # 采样次数
    time_per_subproblem_ms: float     # 每个子问题总时间
    total_subproblems: int            # 总子问题数
    total_time_s: float               # 预估总时间


def estimate_dwave_time(
    n_logical: int,        # 子问题逻辑 qubit 数
    n_rounds: int,         # 迭代轮数
    n_groups_per_round: int,  # 每轮子问题组数
    n_shuffles: int,       # 每轮洗牌次数
) -> DWaveEstimate:
    """
    基于 D-Wave Advantage 6.3 参数估算量子退火时间。

    Advantage 6.3 规格:
      - ~5600 物理 qubit（Pegasus 拓扑）
      - 每个 qubit 连接 ~15 个邻居
      - 退火时间: 0.5~2000 μs（典型 20 μs）
      - 读出时间: ~120 μs
      - 嵌入时间: ~10-50 ms（取决于问题规模）

    对于 n 个逻辑 qubit 的完全连接问题:
      - 需要 ~n^2/4 个物理 qubit 做 minor-embedding
    """
    # Minor-embedding: 完全连接的 n 变量需要约 n^2/4 物理 qubit
    n_physical = max(1, int(np.ceil(n_logical ** 2 / 4)))

    # D-Wave Advantage 典型参数
    embedding_time_ms = min(50, 5 + n_physical * 0.005)  # 随规模增长
    annealing_time_us = 20.0      # 典型退火时间
    readout_time_us = 120.0       # 读出时间
    num_reads = 1000              # 默认采样 1000 次

    # 每个子问题总时间
    time_per_read_us = annealing_time_us + readout_time_us
    time_per_sub_ms = embedding_time_ms + num_reads * time_per_read_us / 1000.0

    # 总子问题数 = 轮数 × 洗牌次数 × 每组子问题数
    total_subs = n_rounds * n_shuffles * n_groups_per_round
    total_time_s = total_subs * time_per_sub_ms / 1000.0

    return DWaveEstimate(
        n_physical_qubits_per_sub=n_physical,
        embedding_time_ms=embedding_time_ms,
        annealing_time_us=annealing_time_us,
        readout_time_us=readout_time_us,
        num_reads=num_reads,
        time_per_subproblem_ms=time_per_sub_ms,
        total_subproblems=total_subs,
        total_time_s=total_time_s,
    )


# ═══════════════════════════════════════════════════════
# 4. 带完整追踪的 QAOA 迭代消元
# ═══════════════════════════════════════════════════════

@dataclass
class RoundRecord:
    """单轮记录"""
    round_num: int
    n_remaining: int
    n_fixed: int
    mean_conf: float
    median_conf: float
    effective_threshold: float
    n_unstable: int
    unstable_ratio: float
    avg_of_unstable: float
    time_vote: float
    time_total: float
    energy_so_far: float  # 当前累积能量估计


@dataclass
class ExperimentResult:
    """完整实验结果"""
    n_vars: int
    config: dict
    qaoa_bits: np.ndarray
    qaoa_energy: float
    qaoa_time: float
    qaoa_rounds: int
    round_records: List[RoundRecord]
    sa_result: SAResult
    dwave_estimate: DWaveEstimate


def run_qaoa_with_tracking(
    linear: np.ndarray,
    quadratic: np.ndarray,
    max_qubits: int = 12,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    boost_alpha: float = 1.0,
    min_coappear: int = 3,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, float, int, List[RoundRecord]]:
    """
    运行 QAOA 迭代消元，逐轮记录追踪数据。

    与 iterative_elimination 不同的是，这里额外记录：
      - 每轮的收敛统计
      - 能量估计（消元后的部分解能量）
    """
    n = len(linear)
    graph = QuboGraph.from_matrix(linear, quadratic)
    constant_term = 0.0
    all_fixed: Dict[int, int] = {}
    id_mapping: Dict[int, int] = {vid: vid for vid in graph.nodes}
    round_records: List[RoundRecord] = []
    round_num = 0

    t_start = time.time()

    while graph.unfixed_count > 0:
        round_num += 1
        unfixed_ids = graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)

        # 动态投票次数
        effective_vote_rounds = compute_dynamic_vote_rounds(
            n_unfixed, max_qubits, min_coappear=min_coappear
        )

        # 多轮随机分割投票
        vote_map: Dict[int, List[int]] = {vid: [] for vid in unfixed_ids}
        t_vote_start = time.time()

        for _ in range(effective_vote_rounds):
            shuffled = unfixed_ids.copy()
            random.shuffle(shuffled)
            groups = [shuffled[i:i + max_qubits] for i in range(0, n_unfixed, max_qubits)]

            for group in groups:
                linear_sub, quad_sub = graph.extract_sub_qubo(group)

                if boost_alpha > 1e-12:
                    from qaoa_iterative_v3 import boost_importance
                    linear_sub, quad_sub = boost_importance(
                        linear_sub, quad_sub, alpha=boost_alpha
                    )

                bits, _ = solve_bruteforce(linear_sub, quad_sub)
                for idx, vid in enumerate(group):
                    vote_map[vid].append(int(bits[idx]))

        t_vote = time.time() - t_vote_start

        # 投票统计
        vote_stats = {}
        for vid, votes in vote_map.items():
            avg = np.mean(votes)
            conf = max(avg, 1.0 - avg)
            val = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}

        confidences = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confidences))
        mean_conf = float(np.mean(confidences))

        if median_conf >= consensus_threshold:
            effective_threshold = consensus_threshold
        else:
            effective_threshold = max(consensus_threshold, median_conf + 0.12)

        # 不稳定统计
        newly_fixed = []
        n_unstable = 0
        unstable_avgs = []
        for vid, stats in vote_stats.items():
            if 0.20 <= stats["avg"] <= 0.80:
                n_unstable += 1
                unstable_avgs.append(stats["avg"])
            if stats["conf"] >= effective_threshold:
                newly_fixed.append((vid, stats["val"]))

        unstable_ratio = n_unstable / max(len(vote_stats), 1)
        avg_of_unstable = float(np.mean(unstable_avgs)) if unstable_avgs else 0.0

        # 死锁检测
        if not newly_fixed:
            if verbose:
                print(f"  R{round_num}: 死锁! 强制分配剩余 {len(vote_stats)} 变量")
            for vid in vote_stats:
                avg = np.mean(vote_map[vid])
                val = 1 if avg >= 0.5 else 0
                newly_fixed.append((vid, val))

        # 固定 + 消元
        for vid, val in newly_fixed:
            node = graph.nodes[vid]
            node.fix(val)
            const_contrib = graph.eliminate_fixed(node)
            constant_term += const_contrib
            orig_id = id_mapping.get(vid, vid)
            all_fixed[orig_id] = val

        # 压缩图：clone_unfixed 返回 (新图, old_id→new_id映射)
        new_graph, old_to_new = graph.clone_unfixed()
        # 更新 ID 映射：new_id → 原始 ID（多级映射链）
        new_mapping = {}
        for old_vid, new_vid in old_to_new.items():
            orig_id = id_mapping.get(old_vid, old_vid)
            new_mapping[new_vid] = orig_id
        id_mapping = new_mapping
        graph = new_graph

        # 能量估计
        qaoa_bits_arr = np.array([all_fixed.get(i, 0) for i in range(n)])
        current_energy = qubo_energy(qaoa_bits_arr, linear, quadratic)

        record = RoundRecord(
            round_num=round_num,
            n_remaining=graph.unfixed_count,
            n_fixed=len(newly_fixed),
            mean_conf=mean_conf,
            median_conf=median_conf,
            effective_threshold=effective_threshold,
            n_unstable=n_unstable,
            unstable_ratio=unstable_ratio,
            avg_of_unstable=avg_of_unstable,
            time_vote=t_vote,
            time_total=time.time() - t_start,
            energy_so_far=current_energy,
        )
        round_records.append(record)

        if verbose:
            print(f"  R{round_num:3d}: 剩余={graph.unfixed_count:4d} | "
                  f"固定={len(newly_fixed):3d} | "
                  f"不稳定={unstable_ratio*100:4.1f}% | "
                  f"E={current_energy:.4f} | "
                  f"耗时={record.time_total:.1f}s")

        if graph.unfixed_count == 0:
            break

    t_total = time.time() - t_start
    qaoa_bits = np.array([all_fixed.get(i, 0) for i in range(n)])
    qaoa_energy = qubo_energy(qaoa_bits, linear, quadratic)

    return qaoa_bits, qaoa_energy, t_total, round_num, round_records


# ═══════════════════════════════════════════════════════
# 5. 主实验流程
# ═══════════════════════════════════════════════════════

def run_full_experiment(
    n_vars: int = 500,
    density: float = 0.03,
    seed: int = 42,
    max_qubits: int = 12,
    verbose: bool = True,
) -> ExperimentResult:
    """
    完整实验：生成问题 → QAOA → SA → D-Wave估算 → 收集数据
    """
    print(f"\n{'='*70}")
    print(f"  大规模 Ising 对比实验")
    print(f"  变量数: {n_vars} | 密度: {density} | 最大qubit: {max_qubits}")
    print(f"{'='*70}")

    # ── 生成问题 ──
    print(f"\n[1/4] 生成随机 Ising 模型...")
    linear, quadratic = generate_random_ising(n_vars, density, seed)
    n_edges = int(np.count_nonzero(np.triu(quadratic, 1)))
    print(f"  变量: {n_vars}, 边数: {n_edges}, 密度: {density*100:.1f}%")

    # ── 运行 SA（先跑，作为参考解）──
    print(f"\n[2/4] 运行模拟退火 (SA)...")
    t_sa_start = time.time()
    max_steps = min(500000, n_vars * 500)
    sa_result = simulated_annealing(
        linear, quadratic,
        T_start=5.0, T_end=0.001,
        cooling_rate=0.9995,
        max_steps=max_steps,
        seed=seed,
        verbose=verbose,
    )
    print(f"  SA 最优能量: {sa_result.best_energy:.6f}")
    print(f"  SA 耗时: {sa_result.time_total:.2f}s")
    print(f"  SA 步数: {sa_result.n_steps}")

    # ── 运行 QAOA 迭代消元 ──
    print(f"\n[3/4] 运行 QAOA 迭代消元...")
    qaoa_bits, qaoa_energy, qaoa_time, qaoa_rounds, round_records = run_qaoa_with_tracking(
        linear, quadratic,
        max_qubits=max_qubits,
        consensus_threshold=CONSENSUS_THRESHOLD_BASE,
        boost_alpha=1.0,
        verbose=verbose,
    )
    print(f"  QAOA 能量: {qaoa_energy:.6f}")
    print(f"  QAOA 耗时: {qaoa_time:.2f}s")
    print(f"  QAOA 轮次: {qaoa_rounds}")

    # ── D-Wave 估算 ──
    print(f"\n[4/4] D-Wave 时间估算...")
    total_groups = sum(
        compute_dynamic_vote_rounds(r.n_remaining + r.n_fixed, max_qubits)
        * max(1, (r.n_remaining + r.n_fixed) // max_qubits)
        for r in round_records
    )
    dwave_est = estimate_dwave_time(
        n_logical=max_qubits,
        n_rounds=qaoa_rounds,
        n_groups_per_round=max(1, n_vars // max_qubits),
        n_shuffles=max(100, compute_dynamic_vote_rounds(n_vars, max_qubits)),
    )
    print(f"  D-Wave 预估: {dwave_est.total_time_s:.1f}s")
    print(f"  物理qubit/子问题: {dwave_est.n_physical_qubits_per_sub}")

    # ── 组装结果 ──
    result = ExperimentResult(
        n_vars=n_vars,
        config={
            "density": density,
            "seed": seed,
            "max_qubits": max_qubits,
            "consensus_threshold": CONSENSUS_THRESHOLD_BASE,
        },
        qaoa_bits=qaoa_bits,
        qaoa_energy=qaoa_energy,
        qaoa_time=qaoa_time,
        qaoa_rounds=qaoa_rounds,
        round_records=round_records,
        sa_result=sa_result,
        dwave_estimate=dwave_est,
    )

    # ── 保存原始数据 ──
    save_path = os.path.join(OUTPUT_DIR, f'ising_exp_{n_vars}vars.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(result, f)
    print(f"\n  原始数据已保存: {save_path}")

    # ── 摘要 ──
    print(f"\n{'='*70}")
    print(f"  实验结果摘要 (N={n_vars})")
    print(f"{'='*70}")
    # 匹配率（与SA对比）
    match_rate = np.mean(qaoa_bits == sa_result.best_bits) * 100
    energy_gap = (qaoa_energy - sa_result.best_energy) / max(abs(sa_result.best_energy), 1e-12) * 100
    print(f"  QAOA vs SA 匹配率: {match_rate:.1f}%")
    print(f"  能量差距: {energy_gap:.4f}%")
    print(f"  {'QAOA 更优!' if energy_gap < 0 else 'SA 更优' if energy_gap > 0 else '平手'}")
    print(f"")
    print(f"  时间对比:")
    print(f"    QAOA(模拟器): {qaoa_time:.1f}s")
    print(f"    SA(经典):     {sa_result.time_total:.1f}s")
    print(f"    D-Wave(估算):  {dwave_est.total_time_s:.1f}s")
    print(f"{'='*70}")

    return result


# ═══════════════════════════════════════════════════════
# 6. 直接运行入口
# ═══════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='大规模Ising对比实验')
    parser.add_argument('--n', type=int, default=500, help='变量数（默认500）')
    parser.add_argument('--density', type=float, default=0.03, help='边密度')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--max-qubits', type=int, default=12, help='每组最大qubit数')
    parser.add_argument('--no-verbose', action='store_true', help='关闭详细输出')
    args = parser.parse_args()

    result = run_full_experiment(
        n_vars=args.n,
        density=args.density,
        seed=args.seed,
        max_qubits=args.max_qubits,
        verbose=not args.no_verbose,
    )
    print(f"\n实验完成！")
