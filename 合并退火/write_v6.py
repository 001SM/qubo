import os

content = r'''"""
SA迭代消元 v6 -- 随机图分割 + 局部分解 + 全局协调
====================================================
类似 qaoa_in_qaoa 的思路，但用 SA 替代 QAOA。

每轮流程:
  1. 随机分割: shuffle剩余变量，分成k组（每组<=max_qubits=20）
  2. 局部求解: 各组独立跑SA，得到局部最优解
  3. 全局协调: 构建边界变量全局子问题，跑SA协调
  4. 聚合置信度: 局部投票 + 全局投票
  5. 固定高置信度变量，消元，进入下一轮
"""
from __future__ import annotations
import random, time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import sys, os
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qaoa_iterative_v3 import (
    QuboGraph, QuboNode,
    CONSENSUS_THRESHOLD_BASE, CONFIDENCE_OFFSET,
)
from sa_iterative_v4 import (
    compute_sa_vote_rounds,
    BOOST_ALPHA_V4 as BOOST_ALPHA_V6,
    SA_STEPS_PER_N_V4 as SA_STEPS_PER_N_V6,
    SA_STEPS_MIN_V4 as SA_STEPS_MIN_V6,
    MIN_VOTE_ROUNDS, MAX_VOTE_ROUNDS_SA, VOTE_ROUNDS_SCALE,
    extract_graph_matrices, sa_vote_round,
    RoundRecord, SAIterResult, SA_T_START, SA_T_END,
)

MAX_QUBITS_V6 = 20
N_PARTITIONS_V6 = None


def random_partition(variables, max_qubits, seed=42):
    """随机打乱变量列表，分成若干组，每组 <= max_qubits"""
    shuffled = variables.copy()
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    return [shuffled[i:i+max_qubits] for i in range(0, len(shuffled), max_qubits)]


def sa_iterative_v6(
    linear_orig, quadratic_orig,
    max_qubits=MAX_QUBITS_V6,
    n_partitions=None,
    boost_alpha=BOOST_ALPHA_V6,
    sa_steps_per_n=SA_STEPS_PER_N_V6,
    sa_steps_min=SA_STEPS_MIN_V6,
    T_start=SA_T_START, T_end=SA_T_END,
    vote_rounds=None, vote_scale=VOTE_ROUNDS_SCALE,
    min_vote_rounds=MIN_VOTE_ROUNDS,
    consensus_threshold=CONSENSUS_THRESHOLD_BASE,
    confidence_offset=CONFIDENCE_OFFSET,
    adaptive_intensity=True,
    global_coord=True,
    base_seed=42, verbose=True,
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
        print(f"SA-v6 (随机分割+局部求解+全局协调) N={n_total} max_qubits={max_qubits}")
        print(f"{'='*60}")

    while graph.unfixed_count > 0:
        round_num += 1
        t_round_start = time.time()
        unfixed_ids = graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)

        # 1. 随机分割
        effective_max = min(max_qubits, n_unfixed)
        partitions = random_partition(unfixed_ids, effective_max, seed=base_seed+round_num*1000)

        if verbose:
            sizes = [len(p) for p in partitions]
            print(f"\n--- 第{round_num}轮 | 剩余:{n_unfixed} | 分区数:{len(partitions)} | 大小:{sizes} ---")

        # 2. 局部求解：各分区独立跑SA投票
        local_votes = {vid: [] for vid in unfixed_ids}
        for p_idx, part in enumerate(partitions):
            vr = max(5, compute_sa_vote_rounds(len(part), scale=vote_scale, min_rounds=min_vote_rounds) // 2)
            ss = max(sa_steps_min // 2, len(part) * sa_steps_per_n // 2)
            # 提取子问题矩阵
            lin_sub = np.zeros(len(part))
            quad_sub = np.zeros((len(part), len(part)))
            id_map = {vid: i for i, vid in enumerate(part)}
            for i, vi in enumerate(part):
                lin_sub[i] = linear_orig[vi]
                for j, vj in enumerate(part):
                    if j > i:
                        continue
                    quad_sub[i, j] = quadratic_orig[vi, vj]
                    quad_sub[j, i] = quad_sub[i, j]
            sub_vote = sa_vote_round(
                lin_sub, quad_sub, part,
                vote_rounds=vr, max_steps=ss,
                T_start=T_start, T_end=T_end,
                base_seed=base_seed + round_num*10000 + p_idx*100,
                boost_linear=None, boost_quad=None,
            )
            for vid, votes in sub_vote.items():
                local_votes[vid].extend(votes)

        # 3. 全局协调（可选）
        global_votes = {}
        if global_coord and n_unfixed > max_qubits:
            lin_cur, quad_cur, unfixed_ord = extract_graph_matrices(graph)
            gvr = min(10, compute_sa_vote_rounds(n_unfixed, scale=vote_scale, min_rounds=min_vote_rounds) // 3)
            gss = max(sa_steps_min // 2, n_unfixed * sa_steps_per_n // 2)
            g_vote_raw = sa_vote_round(
                lin_cur, quad_cur, unfixed_ord,
                vote_rounds=gvr, max_steps=gss,
                T_start=T_start, T_end=T_end,
                base_seed=base_seed + round_num*10000 + 9999,
                boost_linear=None, boost_quad=None,
            )
            for idx, votes in g_vote_raw.items():
                if idx < len(unfixed_ord):
                    vid = unfixed_ord[idx]
                    global_votes[vid] = votes

        # 4. 聚合置信度
        vote_stats = {}
        for vid in unfixed_ids:
            lv = local_votes.get(vid, [])
            gv = global_votes.get(vid, [])
            all_v = lv + gv if (lv or gv) else []
            if not all_v:
                continue
            avg = float(np.mean(all_v))
            conf = max(avg, 1.0 - avg)
            val = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}

        if not vote_stats:
            vid = unfixed_ids[0]
            vote_stats[vid] = {"avg": 0.5, "conf": 0.5, "val": 0}

        confs = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confs))
        mean_conf = float(np.mean(confs))

        # 5. 自适应阈值
        if median_conf >= consensus_threshold:
            eff_thresh = consensus_threshold
        else:
            eff_thresh = max(consensus_threshold, median_conf + confidence_offset)

        # 6. 筛选可固定变量
        newly_fixed = [(vid, s["val"]) for vid, s in vote_stats.items() if s["conf"] >= eff_thresh]
        n_fixed = len(newly_fixed)
        if verbose:
            print(f"  置信度: 均值={mean_conf:.3f} 中位={median_conf:.3f} 阈值={eff_thresh:.3f}")
            print(f"  固定: {n_fixed}/{n_unfixed}")

        # 7. 死锁检测
        deadlock = 0
        if n_fixed == 0:
            deadlock = n_unfixed
            for vid in unfixed_ids:
                val = vote_stats.get(vid, {"val": 0})["val"]
                newly_fixed.append((vid, val))
            if verbose:
                print(f"  [死锁] 强制固定全部 {deadlock} 个变量")

        # 8. 固定 + 消元
        for vid, val in newly_fixed:
            node = graph.nodes[vid]
            node.fix(val)
            constant_term += graph.eliminate_fixed(node)
            all_fixed[id_mapping.get(vid, vid)] = val

        energy_history.append(constant_term)
        t_round = time.time() - t_round_start
        round_records.append(RoundRecord(
            round_num=round_num, n_remaining=n_unfixed,
            n_fixed_this=len(newly_fixed), n_deadlock=deadlock,
            median_conf=median_conf, threshold=eff_thresh,
            time_s=t_round, sa_steps=0, vote_rounds=0,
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
        print(f"SA-v6 完成! {round_num}轮 总时间={total_time:.2f}s 能量={constant_term:.4f}")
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


def solve_with_sa_v6(linear, quadratic, verbose=False, **kwargs):
    n = len(linear)
    result = sa_iterative_v6(linear, quadratic, verbose=verbose, **kwargs)
    bits = np.array([result.fixed.get(i, 0) for i in range(n)])
    return bits, result.total_energy, result


if __name__ == "__main__":
    import numpy as np
    N = 100
    np.random.seed(42)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.2:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.5
    print("测试 SA-v6 (max_qubits=20)...")
    t0 = time.time()
    s, e, res = solve_with_sa_v6(h, J, verbose=True, max_qubits=20)
    print(f"energy={e:.4f}, time={time.time()-t0:.2f}s, rounds={len(res.round_records)}")
'''

if __name__ == "__main__":
    print("警告: 本生成器内嵌代码已过时，只输出到 *_generated.py，不覆盖现役 sa_iterative_v6.py")
    with open(r'D:\玻色\合并退火\sa_versions\sa_iterative_v6_generated.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print('sa_iterative_v6_generated.py 重写完成')
