"""
SA V4 vs V5 快速验证测试 (N=100)
"""
import sys, os, time
import numpy as np

sys.path.insert(0, r"D:\玻色\合并退火")

from sa_iterative_v4 import sa_iterative_v4
from sa_iterative_v5 import sa_iterative_v5

# 生成小规模Ising模型
N = 100
p_edge = 0.1
np.random.seed(42)

linear = np.random.randn(N) * 0.5
quadratic = np.zeros((N, N))
for i in range(N):
    for j in range(i+1, N):
        if np.random.random() < p_edge:
            J = np.random.randn() * 1.0
            quadratic[i, j] = J
            quadratic[j, i] = J

n_edges = int(np.sum(np.triu(quadratic, 1) != 0))
print(f"N={N}, 边数={n_edges}")

# 计算参考解
print("\n计算参考解...")
best_e = float('inf')
for run in range(5):
    rng = np.random.RandomState(run)
    bits = rng.randint(0, 2, N).astype(np.int8)
    e = float(bits @ quadratic @ bits + linear @ bits)
    T = 5.0
    alpha = 0.999
    for _ in range(20000):
        idx = rng.randint(0, N)
        flip = 1 - 2 * bits[idx]
        delta = linear[idx] * flip
        for j in range(N):
            if j != idx:
                delta += quadratic[idx, j] * flip * (2 * bits[j] - 1)
        if delta < 0 or rng.rand() < np.exp(-delta / max(T, 1e-12)):
            bits[idx] = 1 - bits[idx]
            e += delta
        T *= alpha
    if e < best_e:
        best_e = e
        best_bits = bits.copy()
    print(f"  SA run{run}: {e:.4f}")
print(f"  参考能量: {best_e:.4f}")

# 测试V4
print("\n--- V4 ---")
t0 = time.time()
res4 = sa_iterative_v4(linear, quadratic, 
    boost_alpha=1.0, sa_steps_per_n=80, sa_steps_min=3000, verbose=True)
t4 = time.time() - t0

# 测试V5
print("\n--- V5 ---")
t0 = time.time()
res5 = sa_iterative_v5(linear, quadratic,
    boost_alpha=1.0, sa_steps_per_n=80, sa_steps_min=3000, 
    max_iter=50, verbose=True)
t5 = time.time() - t0

# 汇总
print(f"\n{'='*60}")
print(f"汇总:")
print(f"  参考: {best_e:.4f}")
print(f"  V4:   {res4.total_energy:.4f}  [{t4:.1f}s, {len(res4.round_records)}轮]")
print(f"  V5:   {res5.total_energy:.4f}  [{t5:.1f}s, {len(res5.round_records)}轮]")
print(f"{'='*60}")
