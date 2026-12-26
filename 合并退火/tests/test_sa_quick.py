"""快速验证SA-v1和SA-v4是否正常工作"""
import sys, time
sys.path.insert(0, r'D:\玻色\合并退火')

from experiment_large_ising import generate_random_ising, qubo_energy
from sa_iterative_v1 import sa_iterative_v1
from sa_iterative_v4 import sa_iterative_v4

# 测试N=20（可以对比bruteforce）
linear, quadratic = generate_random_ising(20, density=0.3, seed=42)

# 暴力穷举N=20（2^20=1M，可接受）
import numpy as np
best_e = float('inf')
for k in range(1 << 20):
    bits = np.array([(k >> i) & 1 for i in range(20)], dtype=int)
    e = qubo_energy(bits, linear, quadratic)
    if e < best_e:
        best_e = e
print(f"N=20 精确解: {best_e:.4f}")

# SA-v1
t0 = time.time()
r1 = sa_iterative_v1(linear, quadratic, vote_rounds=15, verbose=True, base_seed=42)
print(f"SA-v1: E={r1.total_energy:.4f} (gap={r1.total_energy-best_e:.4f}), {r1.total_time:.2f}s, {len(r1.round_records)}轮")
print()

# SA-v4
t0 = time.time()
r4 = sa_iterative_v4(linear, quadratic, verbose=True, base_seed=42)
print(f"SA-v4: E={r4.total_energy:.4f} (gap={r4.total_energy-best_e:.4f}), {r4.total_time:.2f}s, {len(r4.round_records)}轮")
