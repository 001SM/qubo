# -*- coding: utf-8 -*-
"""V4 vs V6 对比测试（N=200 和 N=500）"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
import numpy as np

def gen_ising(N, density=0.15, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4
    return h, J

from sa_iterative_v4 import solve_with_sa_v4
from sa_iterative_v6 import solve_with_sa_v6

for N in [200, 500]:
    print(f"\n{'='*60}")
    print(f"N={N}")
    print('='*60)
    h, J = gen_ising(N)

    t0 = time.time()
    bits4, e4, r4 = solve_with_sa_v4(h, J, verbose=False)
    t4 = time.time() - t0
    print(f"V4: energy={e4:.2f}  time={t4:.1f}s  rounds={len(r4.round_records)}")

    t0 = time.time()
    bits6, e6, r6 = solve_with_sa_v6(h, J, verbose=False,
                                      max_qubits=20, n_repeats=15,
                                      sub_sa_runs=3)
    t6 = time.time() - t0
    print(f"V6: energy={e6:.2f}  time={t6:.1f}s  rounds={len(r6.round_records)}")

    print(f"能量差: V6 - V4 = {e6 - e4:.2f}  ({(e6-e4)/abs(e4)*100:.1f}%)")
    print(f"速度:   V4={t4:.1f}s  V6={t6:.1f}s  (V6/V4={t6/t4:.1f}x)")
