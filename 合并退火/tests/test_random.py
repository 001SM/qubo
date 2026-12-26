"""测试: 随机QUBO迭代消元（正确版本）"""
import sys
sys.path.insert(0, r"D:\玻色\合并退火")
from qaoa_iterative_v3 import *
import time, numpy as np, random

np.random.seed(42); random.seed(42)

for n_vars in [15, 20, 25]:
    print(f"\n{'='*50}")
    print(f"测试: {n_vars} 变量随机QUBO")
    print(f"{'='*50}")

    linear = np.random.randn(n_vars) * 0.5
    quad = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if random.random() < 0.3:
                w = np.random.randn() * 0.5
                quad[i, j] = w
                quad[j, i] = w

    # 参考解（n<=15用暴力，>15用经典优化器）
    t0 = time.time()
    if n_vars <= 15:
        ref_bits, ref_energy = solve_bruteforce(linear, quad)
        ref_method = "暴力"
    else:
        ref_bits, ref_energy = solve_classical(linear, quad, maxiter=300, popsize=30)
        ref_method = "差分进化"
    t_ref = time.time() - t0
    print(f"参考解({ref_method}): 能量={ref_energy:.6f}, 耗时={t_ref:.2f}s")

    # 迭代消元
    graph = QuboGraph.from_matrix(linear, quad)
    n_edges = sum(len(n.neighbors) for n in graph.nodes.values()) // 2
    print(f"图: {n_vars}节点, {n_edges}边")

    t0 = time.time()
    result, const_term = iterative_elimination(
        graph,
        max_qubits=6 if n_vars <= 20 else 7,
        vote_rounds=6,
        consensus_threshold=0.80,
        confidence_offset=0.12,
        verbose=True
    )
    t_iter = time.time() - t0

    result_vec = np.array([result.get(i, 0) for i in range(n_vars)])
    iter_energy = compute_qubo_energy(linear, quad, result_vec)
    match = np.sum(result_vec == ref_bits) if ref_bits is not None else 0

    print(f"\n>> 结果:")
    print(f"  迭代消元: {result_vec}")
    if ref_bits is not None:
        print(f"  参考解:   {ref_bits}")
    print(f"  匹配: {match}/{n_vars} = {match/n_vars*100:.1f}%")
    print(f"  能量: 迭代={iter_energy:.6f}, 参考={ref_energy:.6f}, 差距={iter_energy - ref_energy:.6f}")
    print(f"  耗时: 迭代={t_iter:.2f}s, 参考={t_ref:.2f}s")
    print(f"  常数项: {const_term:.6f}")
