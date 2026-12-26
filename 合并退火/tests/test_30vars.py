"""测试: 30变量随机QUBO迭代消元"""
import sys
sys.path.insert(0, r"D:\玻色\合并退火")
from qaoa_iterative_v3 import *
import time
import numpy as np

np.random.seed(42)
random.seed(42)

n_vars = 30
print(f"生成 {n_vars} 变量随机QUBO...")
linear = np.random.randn(n_vars) * 0.5
quad = np.zeros((n_vars, n_vars))
for i in range(n_vars):
    for j in range(i + 1, n_vars):
        if random.random() < 0.3:
            w = np.random.randn() * 0.5
            quad[i, j] = w
            quad[j, i] = w

# 暴力穷举 ground truth
print("暴力穷举...")
t0 = time.time()
exact_bits, exact_energy = solve_bruteforce(linear, quad)
t_exact = time.time() - t0
print(f"  精确解: 能量={exact_energy:.6f}, 耗时={t_exact:.2f}s")

# 迭代消元
graph = QuboGraph.from_matrix(linear, quad)
print(f"图: {len(graph.nodes)} 节点, {sum(len(n.neighbors) for n in graph.nodes.values())//2} 边")

print("\n开始迭代消元...")
t0 = time.time()
result, const_term = iterative_elimination(
    graph,
    max_qubits=7,
    vote_rounds=6,
    consensus_threshold=0.80,
    confidence_offset=0.12,
    verbose=True
)
t_iter = time.time() - t0

result_vec = np.array([result.get(i, 0) for i in range(n_vars)])
iter_energy = compute_qubo_energy(linear, quad, result_vec)
match = np.sum(result_vec == exact_bits)

print(f"\n===== 结果对比 =====")
print(f"迭代消元: {result_vec}")
print(f"暴力穷举: {exact_bits}")
print(f"匹配: {match}/{n_vars} = {match/n_vars*100:.1f}%")
print(f"能量: 迭代={iter_energy:.6f}, 精确={exact_energy:.6f}, 差距={iter_energy - exact_energy:.6f}")
print(f"耗时: 迭代={t_iter:.2f}s, 暴力={t_exact:.2f}s")
print(f"常数项: {const_term:.6f}")
