"""验证 bnb_v2 正确性 + 性能"""
import sys
sys.path.insert(0, r'D:\玻色\合并退火\experiments')

import numpy as np
from itertools import product
from bnb_v2 import solve_bnb_v2

def energy_std(s, J, h):
    s2 = s.astype(np.float64)
    return float(0.5 * np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))

def brute_force(J, h):
    n = J.shape[0]
    best = float('inf')
    best_s = None
    for bits in product([1, -1], repeat=n):
        s = np.array(bits, dtype=np.int8)
        e = energy_std(s, J, h)
        if e < best:
            best = e
            best_s = s
    return best_s, best

for N in [15, 18, 20]:
    print(f"\n=== N={N} ===")
    passed = 0
    for seed in range(5):
        np.random.seed(seed)
        J = np.zeros((N, N))
        for i in range(N):
            for j in range(i+1, N):
                if np.random.random() < 0.3:
                    J[i, j] = np.random.randn()
        J = J + J.T
        np.fill_diagonal(J, 0)
        h = np.random.randn(N) * 0.5
        
        _, e_bf = brute_force(J, h)
        s, e_bnb, nodes, t, to = solve_bnb_v2(J, h, time_limit=120, verbose=False)
        
        ok = abs(e_bnb - e_bf) < 1e-8
        if ok:
            passed += 1
        else:
            print(f"  seed={seed}: FAIL BNB={e_bnb:.6f} BF={e_bf:.6f}  nodes={nodes} t={t:.2f}s")
    
    print(f"  Passed: {passed}/5")
