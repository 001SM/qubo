"""
V4 大规模测试: N=1000, N=2000
（V5在大规模上太慢，先只看V4的scaling表现）
"""
import sys, time
import numpy as np
sys.path.insert(0, r"D:\玻色\合并退火")
from sa_iterative_v4 import sa_iterative_v4

for N in [1000, 2000]:
    p_edge = 0.02 if N == 1000 else 0.01
    np.random.seed(42)
    
    print(f"\n{'='*60}")
    print(f"N={N}, p_edge={p_edge}")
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
    
    t0 = time.time()
    res = sa_iterative_v4(linear, quadratic,
        boost_alpha=1.0,
        sa_steps_per_n=50,   # N=2000时减少步数
        sa_steps_min=2000,
        vote_scale=2.0,
        verbose=True)
    t = time.time() - t0
    
    print(f">>> V4 N={N}: 能量={res.total_energy:.4f}  时间={t:.1f}s  轮数={len(res.round_records)}")
