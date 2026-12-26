import os

content = r'''"""
SA迭代消元 v6 -- 随机分区投票聚合
======================================
核心思路：每轮跑 K 次随机分区，聚合投票得到置信度。
"""

from __future__ import annotations

import random
import time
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
from sa_iterative_v4 import (
    BOOST_ALPHA_V4 as BOOST_ALPHA_V6,
    SA_STEPS_PER_N_V4 as SA_STEPS_PER_N_V6,
    SA_STEPS_MIN_V4 as SA_STEPS_MIN_V6,
    MIN_VOTE_ROUNDS,
    VOTE_ROUNDS_SCALE,
    extract_graph_matrices,
    RoundRecord,
    SAIterResult,
    SA_T_START, SA_T_END,
)


MAX_QUBITS_V6    = 20
N_REPEATS_V6     = 15
SA_RUNS_PER_GROUP  = 3


def random_partition(variables, max_qubits, seed=42):
    shuffled = variables.copy()
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    return [shuffled[i:i+max_qubits] for i in range(0, len(shuffled), max_qubits)]


def solve_subgraph(linear_sub, quad_sub, n_vars, sa_steps, T_start, T_end, seed):
    rng = np.random.RandomState(seed)
    bits = rng.randint(0, 2, n_vars).astype(np.int8)
    energy = float(bits @ quad_sub @ bits + linear_sub @ bits)
    best_bits = bits.copy()
    best_energy = energy
    T = T_start
    alpha = (T_end / T_start) ** (1.0 / max(sa_steps, 1))
    for _ in range(sa_steps):
        idx = rng.randint(0, n_vars)
        bits_new = bits.copy()
        bits_new[idx] = 1 - bits_new[idx]
        delta = linear_sub[idx] * (2 * bits_new[idx] - 1)
        for j in range(n_vars):
            if j != idx:
                delta += quad_sub[idx, j] * (2 * bits_new[idx] - 1) * (2 * bits[j] - 1)
        if delta < 0 or rng.rand() < np.exp(-delta / T):
            bits = bits_new
            energy += delta
            if energy < best_energy:
                best_energy = energy
                best_bits = bits.copy()
        T *= alpha
    return best_bits


def sa_iterative_v6(
    linear_orig,
    quadratic_orig,
    max_qubits=MAX_QUBITS_V6,
    n_repeats=N_REPEATS_V6,
    sa_runs_per_group=SA_RUNS_PER_GROUP,
    boost_alpha=BOOST_ALPHA_V6,
    sa_steps_per_n=SA_STEPS_PER_N_V6,
    sa_steps_min=SA_STEPS_MIN_V6,
    T_start=SA_T_START,
    T_end=SA_T_END,
    consensus_threshold=CONSENSUS_THRESHOLD_BASE,
    confidence_offset=CONFIDENCE_OFFSET,
    base_seed=42,
    verbose=True,
) -> SAIterResult:
    graph = QuboGraph.from_matrix(linear_orig, quadratic_orig)
    n_total = len(linear_orig)
    constant_term = 0.0
    all_fixed = {}
    id_mapping = {vid: vid for vid in graph.nodes}
    round_records = []
    energy_history = []
    round_num = 0
    t_start_total = time.time()

    if verbose:
        print(f"\n{'='*60}")
        print(f"SA-v6 (随机分区投票聚合)")
        print(f"  N={n_total}, max_qubits={max_qubits}, n_repeats={n_repeats}")
        print(f"  SA: T={T_start}->{T_end}, steps=N*{sa_steps_per_n}")
        print(f"{'='*60}")

    while graph.unfixed_count > 0:
        round_num += 1
        t_round_start = time.time()
        unfixed_ids = graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)
        lin_cur, quad_cur, unfixed_ordered = extract_graph_matrices(graph)

        # 1. 重复 K 次随机分区，聚合投票
        vote_acc = {vid: [] for vid in unfixed_ids}
        for repeat in range(n_repeats):
            seed_r = base_seed + round_num * 10000 + repeat * 100
            partitions = random_partition(unfixed_ids, max_qubits, seed=seed_r)
            for p_idx, part in enumerate(partitions):
                n_sub = len(part)
                lin_sub = np.zeros(n_sub)
                quad_sub = np.zeros((n_sub, n_sub))
                id_map_sub = {}
                for i, vi in enumerate(part):
                    idx_i = unfixed_ordered.index(vi) if vi in unfixed_ordered else -1
                    if idx_i >= 0:
                        lin_sub[i] = lin_cur[idx_i]
                        id_map_sub[vi] = i
                for i, vi in enumerate(part):
                    idx_i = unfixed_ordered.index(vi) if vi in unfixed_ordered else -1
                    if idx_i < 0:
                        continue
                    for j, vj in enumerate(part):
                        if j <= i:
                            continue
                        idx_j = unfixed_ordered.index(vj) if vj in unfixed_ordered else -1
                        if idx_j >= 0 and idx_i >= 0:
                            quad_sub[i, j] = quad_cur[idx_i, idx_j]
                            quad_sub[j, i] = quad_sub[i, j]

                sa_steps_sub = max(500, n_sub * 30)
                best_sol = None
                best_e = float('inf')
                for run_i in range(sa_runs_per_group):
                    sol = solve_subgraph(
                        lin_sub, quad_sub, n_sub,
                        sa_steps=sa_steps_sub,
                        T_start=T_start, T_end=T_end,
                        seed=seed_r + p_idx * 10 + run_i
                    )
                    e = float(sol @ quad_sub @ sol + lin_sub @ sol)
                    if e < best_e:
                        best_e = e
                        best_sol = sol

                for i, vid in enumerate(part):
                    vote_acc[vid].append(int(best_sol[i]))

        # 2. 计算置信度
        vote_stats = {}
        for vid, votes in vote_acc.items():
            if not votes:
                continue
            avg = float(np.mean(votes))
            conf = max(avg, 1.0 - avg)
            val = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}
        for vid in unfixed_ids:
            if vid not in vote_stats:
                vote_stats[vid] = {"avg": 0.5, "conf": 0.5, "val": 0}
        confs = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confs))
        mean_conf = float(np.mean(confs))

        # 3. 自适应阈值（中位低时降低阈值）
        if median_conf >= consensus_threshold:
            eff_thresh = consensus_threshold
        else:
            eff_thresh = max(consensus_threshold - 0.05, median_conf)

        # 4. 筛选可固定变量
        newly_fixed = [
            (vid, s["val"])
            for vid, s in vote_stats.items()
            if s["conf"] >= eff_thresh
        ]
        n_fixed = len(newly_fixed)
        if verbose:
            print(f"\n--- 第{round_num}轮 | 剩余:{n_unfixed} | 重复:{n_repeats}次 ---")
            print(f"  置信度: 均值={mean_conf:.3f}, 中位={median_conf:.3f}, 阈值={eff_thresh:.3f}")
            print(f"  固定: {n_fixed}/{n_unfixed}")

        # 5. 死锁检测
        deadlock = 0
        if n_fixed == 0:
            deadlock = n_unfixed
            sorted_v = sorted(vote_stats.items(), key=lambda x: x[1]["conf"], reverse=True)
            for vid, s in sorted_v:
                newly_fixed.append((vid, s["val"]))
            if verbose:
                print(f"  [死锁] 强制固定全部 {deadlock} 个变量")

        # 6. 固定 + 消元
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
            n_deadlock=deadlock,
            median_conf=median_conf,
            threshold=eff_thresh,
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

    total_time = time.time() - t_start_total
    if verbose:
        print(f"\n{'='*60}")
        print(f"SA-v6 完成! {round_num}轮  总时间={total_time:.2f}s")
        print(f"{'='*60}")

    result_bits = np.array([all_fixed.get(i, 0) for i in range(n_total)])
    final_energy = float(result_bits @ quadratic_orig @ result_bits + linear_orig @ result_bits)
    return SAIterResult(
        method="SA-v6-random-partition",
        fixed=all_fixed,
        constant_term=constant_term,
        total_energy=final_energy,
        total_time=total_time,
        round_records=round_records,
        energy_per_round=energy_history,
    )


def solve_with_sa_v6(
    linear,
    quadratic,
    verbose=False,
    **kwargs
) -> Tuple[np.ndarray, float, SAIterResult]:
    n = len(linear)
    result = sa_iterative_v6(linear, quadratic, verbose=verbose, **kwargs)
    bits = np.array([result.fixed.get(i, 0) for i in range(n)])
    return bits, result.total_energy, result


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
    print(f"测试 SA-v6 (N={N})...")
    t0 = time.time()
    s, e, res = solve_with_sa_v6(
        h, J, verbose=True,
        max_qubits=20,
        n_repeats=10,
        sa_runs_per_group=2,
    )
    print(f"energy={e:.4f}, time={time.time()-t0:.2f}s, rounds={len(res.round_records)}")
'''

if __name__ == "__main__":
    print("警告: 本生成器内嵌代码已过时，只输出到 *_generated.py，不覆盖现役 sa_iterative_v6.py")
    with open(r'D:\玻色\合并退火\sa_versions\sa_iterative_v6_generated.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print('V6文件已写入 sa_iterative_v6_generated.py')
