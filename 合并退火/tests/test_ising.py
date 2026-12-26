"""测试: 项目真实 Ising 模型数据"""
import sys
sys.path.insert(0, r"D:\玻色\合并退火")
from qaoa_iterative_v3 import *
import time, numpy as np

DATA_DIR = r"D:\玻色\合并退火\data"

# ── 测试1: 60变量 Ising 子问题 (~1700参数) ──
print("=" * 60)
print("测试: 真实 Ising 数据 - 60变量子问题")
print("=" * 60)

linear_full, constraint_full = load_ising_data(DATA_DIR)
linear_sub, quad_sub = extract_subproblem(
    linear_full, constraint_full,
    n_vars=60, start_idx=0, penalty=1.0
)

# 统计参数
triu_nnz = int(np.sum(np.triu(quad_sub, 1) != 0))
diag_nnz = int(np.sum(linear_sub != 0))
total_params = triu_nnz + diag_nnz
print(f"总参数: {total_params} (边={triu_nnz}, 对角={diag_nnz})")

# 参考解（经典优化器，整问题求解）
print("计算参考解（差分进化 整问题）...")
t0 = time.time()
ref_bits, ref_energy = solve_classical(linear_sub, quad_sub, maxiter=200, popsize=20)
t_ref = time.time() - t0
print(f"参考解: 能量={ref_energy:.6f}, 耗时={t_ref:.2f}s")

# 迭代消元
graph = QuboGraph.from_matrix(linear_sub, quad_sub)
n_edges = sum(len(n.neighbors) for n in graph.nodes.values()) // 2
print(f"图: {60}节点, {n_edges}边")

print("\n开始迭代消元...")
t0 = time.time()
result, const_term = iterative_elimination(
    graph,
    max_qubits=8,
    vote_rounds=8,
    consensus_threshold=0.80,
    confidence_offset=0.12,
    verbose=True
)
t_iter = time.time() - t0

result_vec = np.array([result.get(i, 0) for i in range(60)])
iter_energy = compute_qubo_energy(linear_sub, quad_sub, result_vec)
match = np.sum(result_vec == ref_bits)

n1 = int(np.sum(result_vec))
print(f"\n>> 结果汇总:")
print(f"  迭代消元: n1={n1}, n0={60-n1}")
print(f"  参考解:   n1={int(np.sum(ref_bits))}, n0={60-int(np.sum(ref_bits))}")
print(f"  匹配: {match}/60 = {match/60*100:.1f}%")
print(f"  能量: 迭代={iter_energy:.6f}, 参考={ref_energy:.6f}, 差距={iter_energy - ref_energy:.6f}")
print(f"  耗时: 迭代={t_iter:.2f}s, 参考={t_ref:.2f}s")
print(f"  常数项: {const_term:.6f}")

# ── 测试2: 80变量 Ising 子问题 (~3100参数) ──
print("\n\n" + "=" * 60)
print("测试: 真实 Ising 数据 - 80变量子问题")
print("=" * 60)

linear_sub2, quad_sub2 = extract_subproblem(
    linear_full, constraint_full,
    n_vars=80, start_idx=100, penalty=1.0
)

triu_nnz2 = int(np.sum(np.triu(quad_sub2, 1) != 0))
diag_nnz2 = int(np.sum(linear_sub2 != 0))
total_params2 = triu_nnz2 + diag_nnz2
print(f"总参数: {total_params2} (边={triu_nnz2}, 对角={diag_nnz2})")

print("计算参考解（差分进化 整问题）...")
t0 = time.time()
ref_bits2, ref_energy2 = solve_classical(linear_sub2, quad_sub2, maxiter=150, popsize=15)
t_ref2 = time.time() - t0
print(f"参考解: 能量={ref_energy2:.6f}, 耗时={t_ref2:.2f}s")

graph2 = QuboGraph.from_matrix(linear_sub2, quad_sub2)
n_edges2 = sum(len(n.neighbors) for n in graph2.nodes.values()) // 2
print(f"图: {80}节点, {n_edges2}边")

print("\n开始迭代消元...")
t0 = time.time()
result2, const_term2 = iterative_elimination(
    graph2,
    max_qubits=10,
    vote_rounds=8,
    consensus_threshold=0.80,
    confidence_offset=0.12,
    verbose=True
)
t_iter2 = time.time() - t0

result_vec2 = np.array([result2.get(i, 0) for i in range(80)])
iter_energy2 = compute_qubo_energy(linear_sub2, quad_sub2, result_vec2)
match2 = np.sum(result_vec2 == ref_bits2)

n1_2 = int(np.sum(result_vec2))
print(f"\n>> 结果汇总:")
print(f"  迭代消元: n1={n1_2}, n0={80-n1_2}")
print(f"  参考解:   n1={int(np.sum(ref_bits2))}, n0={80-int(np.sum(ref_bits2))}")
print(f"  匹配: {match2}/80 = {match2/80*100:.1f}%")
print(f"  能量: 迭代={iter_energy2:.6f}, 参考={ref_energy2:.6f}, 差距={iter_energy2 - ref_energy2:.6f}")
print(f"  耗时: 迭代={t_iter2:.2f}s, 参考={t_ref2:.2f}s")
print(f"  常数项: {const_term2:.6f}")

# ── 最终汇总 ──
print("\n\n" + "=" * 60)
print("最终汇总")
print("=" * 60)
print(f"{'测试':<25s} {'变量':>5s} {'参数数':>8s} {'迭代能量':>12s} {'参考能量':>12s} {'差距':>10s} {'匹配':>7s} {'迭代耗时':>9s}")
print("-" * 84)
print(f"{'Ising-60变量':<25s} {60:>5d} {total_params:>8d} {iter_energy:>12.4f} {ref_energy:>12.4f} {iter_energy-ref_energy:>10.4f} {match/60*100:>6.1f}% {t_iter:>8.2f}s")
print(f"{'Ising-80变量':<25s} {80:>5d} {total_params2:>8d} {iter_energy2:>12.4f} {ref_energy2:>12.4f} {iter_energy2-ref_energy2:>10.4f} {match2/80*100:>6.1f}% {t_iter2:>8.2f}s")
print("-" * 84)
