"""测试: 非平凡 Ising 模型（有正负系数的稠密 QUBO）"""
import sys
sys.path.insert(0, r"D:\玻色\合并退火")
from qaoa_iterative_v3 import *
import time, numpy as np, random

np.random.seed(42); random.seed(42)

# ── 生成非平凡 Ising 模型 ────────────────────────────────────────
# 模拟真实 Ising 结构：有正有负的线性项 + 稠密二次项
# 尺度: 60变量 ~1800参数, 80变量 ~3200参数
for n_vars in [60, 80]:
    print(f"\n{'='*60}")
    print(f"非平凡 Ising 模型: {n_vars} 变量")
    print(f"{'='*60}")

    # 线性项：正负各半（模拟 Ising 磁场，h_i ∈ [-1,+1]）
    linear = (np.random.rand(n_vars) - 0.5) * 2.0  # [-1, +1]

    # 二次项：稠密 Ising 耦合矩阵（密度 ~50%），J_ij ∈ [-1,+1]
    quad = np.zeros((n_vars, n_vars))
    n_edges = 0
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if random.random() < 0.5:
                w = (random.random() - 0.5) * 2.0  # [-1, +1]
                quad[i, j] = w
                quad[j, i] = w
                n_edges += 1

    total_params = n_edges + n_vars
    print(f"总参数: {total_params} (边={n_edges}, 对角={n_vars})")

    # 参考解（经典优化器）
    print("计算参考解（差分进化）...")
    t0 = time.time()
    ref_bits, ref_energy = solve_classical(linear, quad, maxiter=250, popsize=25)
    t_ref = time.time() - t0
    n1_ref = int(np.sum(ref_bits))
    print(f"参考解: 能量={ref_energy:.6f}, n1={n1_ref}, n0={n_vars-n1_ref}, 耗时={t_ref:.2f}s")

    # 迭代消元
    graph = QuboGraph.from_matrix(linear, quad)
    print(f"图: {n_vars}节点, {n_edges}边")
    print("开始迭代消元...")

    t0 = time.time()
    result, const_term = iterative_elimination(
        graph,
        max_qubits=8 if n_vars <= 60 else 10,
        vote_rounds=8,
        consensus_threshold=0.80,
        confidence_offset=0.12,
        verbose=True
    )
    t_iter = time.time() - t0

    result_vec = np.array([result.get(i, 0) for i in range(n_vars)])
    iter_energy = compute_qubo_energy(linear, quad, result_vec)
    match = np.sum(result_vec == ref_bits)
    n1_iter = int(np.sum(result_vec))

    print(f"\n>> 结果:")
    print(f"  迭代消元: n1={n1_iter}, n0={n_vars-n1_iter}, 能量={iter_energy:.6f}")
    print(f"  参考解:   n1={n1_ref}, n0={n_vars-n1_ref}, 能量={ref_energy:.6f}")
    print(f"  匹配: {match}/{n_vars} = {match/n_vars*100:.1f}%")
    print(f"  能量差距: {iter_energy - ref_energy:.6f}")
    print(f"  耗时: 迭代={t_iter:.2f}s (vs 参考={t_ref:.2f}s)")
    print(f"  常数项: {const_term:.6f}")

# ── 最终汇总 ──
print("\n\n" + "=" * 60)
print("汇总: 非平凡 Ising 模型测试")
print("=" * 60)
