"""
SA V4 vs V5 N=500 Ising模型对比测试
"""
import sys, time
import numpy as np
sys.path.insert(0, r"D:\玻色\合并退火")

from sa_iterative_v4 import sa_iterative_v4
from sa_iterative_v5 import sa_iterative_v5

N = 500
p_edge = 0.03
np.random.seed(42)

print(f"生成Ising模型: N={N}, p_edge={p_edge}...")
linear = np.random.randn(N) * 0.5
quadratic = np.zeros((N, N))
for i in range(N):
    for j in range(i+1, N):
        if np.random.random() < p_edge:
            J = np.random.randn() * 1.0
            quadratic[i, j] = J
            quadratic[j, i] = J

n_edges = int(np.sum(np.triu(quadratic, 1) != 0))
print(f"边数={n_edges}")

# V4
print("\n========== V4 ==========")
t0 = time.time()
res4 = sa_iterative_v4(linear, quadratic,
    boost_alpha=1.0,
    sa_steps_per_n=60,
    sa_steps_min=2000,
    vote_scale=2.0,  # 减少投票轮数
    verbose=True)
t4 = time.time() - t0

# V5（减少max_iter，加速）
print("\n========== V5 ==========")
t0 = time.time()
res5 = sa_iterative_v5(linear, quadratic,
    boost_alpha=1.0,
    sa_steps_per_n=60,
    sa_steps_min=2000,
    vote_scale=2.0,
    max_iter=50,
    conf_thresh_init=0.95,
    verbose=True)
t5 = time.time() - t0

# 汇总
print(f"\n{'='*70}")
print(f"N={N} Ising模型对比")
print(f"{'='*70}")
print(f"  V4: 能量={res4.total_energy:.4f}  时间={t4:.1f}s  轮数={len(res4.round_records)}")
print(f"  V5: 能量={res5.total_energy:.4f}  时间={t5:.1f}s  轮数={len(res5.round_records)}")
print(f"  能量差(V5-V4): {res5.total_energy - res4.total_energy:.4f}")
print(f"  时间比(V5/V4): {t5/t4:.1f}x")
print(f"{'='*70}")
