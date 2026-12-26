"""
验证修复后 BNB 的正确性
"""
import sys, os
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\experiments')

import numpy as np
from itertools import product
from branch_and_bound import solve_bnb, solve_bnb_iterative

def energy_std(s, J, h):
    """标准 Ising: 0.5*s^T*J*s + h^T*s"""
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

# 测试 lower_bound 有效性（模拟 BNB 内部逻辑）
def test_lower_bound_consistency(J, h, n_trials=500):
    n = J.shape[0]
    errors = 0
    
    for trial in range(n_trials):
        n_fixed = np.random.randint(1, min(n, 10))
        fixed_idx = np.random.choice(n, n_fixed, replace=False)
        
        fixed = np.zeros(n, dtype=bool)
        partial_s = np.zeros(n, dtype=np.int8)
        for idx in fixed_idx:
            fixed[idx] = True
            partial_s[idx] = np.random.choice([1, -1])
        
        # 计算下界（与 BNB 内部一致）
        lb = 0.0
        # fixed-fixed
        for i in range(n):
            if fixed[i]:
                lb += h[i] * partial_s[i]
                for j in range(i+1, n):
                    if fixed[j]:
                        lb += J[i,j] * partial_s[i] * partial_s[j]
        # unfixed linear + unfixed-unfixed
        for i in range(n):
            if fixed[i]: continue
            coeff = h[i] + np.sum(J[i, fixed] * partial_s[fixed].astype(np.float64))
            lb += -abs(coeff)
            for j in range(i+1, n):
                if not fixed[j]:
                    lb += -abs(J[i,j])
        
        # 真最小值
        unfixed_idx = [i for i in range(n) if not fixed[i]]
        if len(unfixed_idx) > 12:
            continue
        
        true_min = float('inf')
        for bits in product([1, -1], repeat=len(unfixed_idx)):
            s_test = partial_s.copy()
            for i, val in zip(unfixed_idx, bits):
                s_test[i] = val
            e = energy_std(s_test, J, h)
            if e < true_min:
                true_min = e
        
        if lb > true_min + 1e-10:
            errors += 1
            if errors <= 3:
                print(f"  ERROR! lb={lb:.6f} > true_min={true_min:.6f}")
    
    print(f"  {n_trials} tests, {errors} errors (should be 0)")
    return errors == 0

# 测试 BNB vs 暴力
def test_bnb_correctness(N=15, n_instances=8):
    print(f"\n=== BNB solve_bnb vs BF (N={N}) ===")
    passed = 0
    for seed in range(n_instances):
        np.random.seed(seed)
        J = np.zeros((N, N))
        for i in range(N):
            for j in range(i+1, N):
                if np.random.random() < 0.3:
                    J[i, j] = np.random.randn()
        J = J + J.T
        np.fill_diagonal(J, 0)
        h = np.random.randn(N) * 0.4
        
        _, best_e_bf = brute_force(J, h)
        bnb_s, bnb_e, _, _ = solve_bnb(J, h, verbose=False)
        
        if abs(bnb_e - best_e_bf) < 1e-8:
            passed += 1
        else:
            print(f"  seed={seed}: FAIL BNB={bnb_e:.4f} BF={best_e_bf:.4f}")
    
    print(f"  Passed: {passed}/{n_instances}")

if __name__ == '__main__':
    np.random.seed(12345)
    
    print("=== Test 1: lower_bound consistency (N=15) ===")
    N = 15
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.3:
                J[i, j] = np.random.randn()
    J = J + J.T
    np.fill_diagonal(J, 0)
    h = np.random.randn(N) * 0.5
    test_lower_bound_consistency(J, h, n_trials=2000)
    
    print("\n=== Test 2: lower_bound consistency (N=15, different instance) ===")
    np.random.seed(99999)
    J2 = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.3:
                J2[i, j] = np.random.randn()
    J2 = J2 + J2.T
    np.fill_diagonal(J2, 0)
    h2 = np.random.randn(N) * 0.5
    test_lower_bound_consistency(J2, h2, n_trials=2000)
    
    test_bnb_correctness(N=15, n_instances=8)
    test_bnb_correctness(N=18, n_instances=5)
