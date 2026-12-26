"""
qaoa_iterative_v3.py 的 v4 对比测试
===================================
测试三个投票策略对匹配率的影响：
  A. 固定 10 轮（原 v3 默认）
  B. 动态投票（min_coappear=3）
  C. 动态投票 + 指数增强（alpha=1.0）

每个测试跑 3 次取平均，消除随机性。
"""

import sys, os, time, random
import numpy as np

sys.path.insert(0, r"D:\玻色\合并退火")
from qaoa_iterative_v3 import (
    QuboGraph, iterative_elimination, 
    compute_dynamic_vote_rounds,
    solve_bruteforce, solve_classical,
    load_ising_data, extract_subproblem,
)


def run_ising_test(n_vars=60, label="", offset=None):
    """
    从项目数据加载 Ising 模型子问题，生成非平凡混合系数，测试三种策略。
    """
    np.random.seed(42)
    random.seed(42)

    # 加载真实拓扑
    objective_diag, constraint_sparse = load_ising_data(
        r"D:\玻色\合并退火\data", "A_constraint_old.npz", "A_obj1.npz"
    )

    # 提取子问题：取前 n_vars 变量，offset 控制起始位置
    start_idx = int(offset) if offset else 0
    sub_linear, sub_constraint_quad = extract_subproblem(
        objective_diag, constraint_sparse,
        n_vars=n_vars, start_idx=start_idx, penalty=1.0
    )

    # 构造 QUBO 图（约束 + 目标 → 单能量函数）
    linear = np.zeros(n_vars)
    quad = np.zeros((n_vars, n_vars))

    # 目标项（混合正负系数）
    for i in range(n_vars):
        linear[i] = np.random.choice([-0.5, 0.8, -1.0, 1.2, -0.3]) * (i % 3 + 1) * 0.5
    # 约束拓扑（来自真实数据）
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if sub_constraint_quad[i, j] != 0:
                w = np.random.choice([-0.4, 0.6, -0.8, 1.0, -0.2]) * 0.5
                quad[i, j] = w
                quad[j, i] = w

    graph = QuboGraph.from_matrix(linear, quad)

    # 计算参数数
    n_params = int(np.sum(np.triu(quad, 1) != 0)) + int(np.sum(np.abs(linear) > 1e-12))
    
    # 参考解: 差分进化整问题
    ref_bits, ref_energy = solve_classical(linear, quad, maxiter=500, popsize=30)

    return graph, linear, quad, ref_bits, ref_energy, n_params


def match_rate(result, ref_bits, n_vars):
    """计算匹配率"""
    rv = np.array([result.get(i, 0) for i in range(n_vars)])
    return np.sum(rv == ref_bits) / n_vars


def test_single(linear, quad, n_vars, ref_bits, vote_rounds, boost_alpha, label, runs=3):
    """单策略多次测试"""
    times = []
    matches = []

    for run_i in range(runs):
        graph = QuboGraph.from_matrix(linear, quad)  # 每次重新建图
        t0 = time.time()
        result, const = iterative_elimination(
            graph,
            max_qubits=10,
            vote_rounds=vote_rounds,
            boost_alpha=boost_alpha,
            min_coappear=3,
            verbose=False
        )
        elapsed = time.time() - t0
        mr = match_rate(result, ref_bits, n_vars)

        times.append(elapsed)
        matches.append(mr)

        print(f"  [{label}] run{run_i+1}: 匹配率={mr*100:.1f}%, 耗时={elapsed:.2f}s")

    avg_match = np.mean(matches)
    avg_time = np.mean(times)
    return avg_match, avg_time


def main():
    print("=" * 70)
    print("v4 对比测试: 固定投票 vs 动态投票 vs 动态+指数增强")
    print("=" * 70)

    # 先展示动态投票公式的直观数字
    print("\n动态投票公式: V = c * (N-1) / (K-1)  (c=3, K=10)")
    for N in [20, 40, 60, 80, 100, 200, 500, 1000]:
        v = compute_dynamic_vote_rounds(N, 10, min_coappear=3)
        print(f"  N={N:4d} → V={v:3d} 轮")
    print(f"  (原始固定值: V=10)")

    # ── 测试 1: 60 变量 ──
    print(f"\n{'─'*70}")
    print("测试1: 60 变量 Ising 模型")
    print(f"{'─'*70}")

    graph60, lin60, quad60, ref60, ref_e60, n_params60 = run_ising_test(60, "60vars")
    print(f"  参数数: {n_params60}")
    print(f"  参考解能量: {ref_e60:.4f}")

    for label, vr, ba in [
        ("A.固定10轮", 10, 0.0),
        ("B.动态投票", None, 0.0),
        ("C.动态+增强", None, 1.0),
    ]:
        mr, t = test_single(lin60, quad60, 60, ref60, vr, ba, label, runs=3)
        vr_display = f"动态(~{compute_dynamic_vote_rounds(60,10)})" if vr is None else str(vr)
        print(f"  >> {label}: 匹配率={mr*100:.1f}%, 平均耗时={t:.2f}s, 投票={vr_display}")

    # ── 测试 2: 80 变量 ──
    print(f"\n{'─'*70}")
    print("测试2: 80 变量 Ising 模型")
    print(f"{'─'*70}")

    graph80, lin80, quad80, ref80, ref_e80, n_params80 = run_ising_test(80, "80vars")
    print(f"  参数数: {n_params80}")
    print(f"  参考解能量: {ref_e80:.4f}")

    for label, vr, ba in [
        ("A.固定10轮", 10, 0.0),
        ("B.动态投票", None, 0.0),
        ("C.动态+增强", None, 1.0),
    ]:
        mr, t = test_single(lin80, quad80, 80, ref80, vr, ba, label, runs=3)
        vr_display = f"动态(~{compute_dynamic_vote_rounds(80,10)})" if vr is None else str(vr)
        print(f"  >> {label}: 匹配率={mr*100:.1f}%, 平均耗时={t:.2f}s, 投票={vr_display}")

    # ── 汇总 ──
    print(f"\n{'='*70}")
    print("汇总表")
    print(f"{'='*70}")
    print(f"{'策略':20s} {'60var匹配率':>10s} {'80var匹配率':>10s} {'60var耗时':>10s} {'80var耗时':>10s}")
    print(f"{'-'*60}")

    # 收集结果做汇总
    results = {}
    for nv in [60, 80]:
        _, lin, quad, ref, _, _ = run_ising_test(nv, f"{nv}vars_summary")
        for label, vr, ba in [
            ("固定10轮", 10, 0.0),
            ("动态投票", None, 0.0),
            ("动态+增强", None, 1.0),
        ]:
            mr, t = test_single(lin, quad, nv, ref, vr, ba, label, runs=1)  # 汇总只跑1次，前面已经3次了
            key = label
            if key not in results:
                results[key] = {}
            results[key][nv] = (mr, t)

    for label in ["固定10轮", "动态投票", "动态+增强"]:
        mr60 = results[label].get(60, (0,0))[0]
        mr80 = results[label].get(80, (0,0))[0]
        t60 = results[label].get(60, (0,0))[1]
        t80 = results[label].get(80, (0,0))[1]
        print(f"{label:20s} {mr60*100:9.1f}% {mr80*100:9.1f}% {t60:9.2f}s {t80:9.2f}s")

    print(f"\n{'='*70}")
    print("结论:")
    vr60 = compute_dynamic_vote_rounds(60, 10, 3)
    vr80 = compute_dynamic_vote_rounds(80, 10, 3)
    print(f"  动态投票: 60变量={vr60}轮, 80变量={vr80}轮 (vs 固定10轮)")
    print(f"  指数增强: alpha=1.0, 放大高权重变量系数")
    print("=" * 70)


if __name__ == "__main__":
    main()
