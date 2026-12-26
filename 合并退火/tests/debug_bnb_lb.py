"""
测试 BNB lower_bound 的数学有效性
对随机实例 + 随机部分赋值，验证 lb <= 真最小值（暴力枚举未固定变量）
"""
import sys, os
sys.path.insert(0, r'D:\玻色\合并退火\experiments')

import numpy as np
from branch_and_bound import solve_bnb, solve_bnb_iterative
from itertools import product

def energy(s, J, h):
    """Ising energy: s in {-1, +1}，与 solve_bnb_iterative 一致（0.5*s^T J s + h*s）"""
    s2 = s.astype(np.float64)
    return float(0.5 * np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))

def brute_force(J, h):
    """暴力枚举所有 2^N 种赋值，返回最优能量"""
    n = J.shape[0]
    best = float('inf')
    best_s = None
    for bits in product([1, -1], repeat=n):
        s = np.array(bits, dtype=np.int8)
        e = energy(s, J, h)
        if e < best:
            best = e
            best_s = s
    return best_s, best

def test_lower_bound(J, h, n_trials=500):
    """测试 lower_bound: 随机生成部分赋值，检查 lb <= 真最小值"""
    n = J.shape[0]
    errors = 0
    
    # 用 solve_bnb 的 lower_bound（内部函数，需要手动复制）
    # 改用 solve_bnb_iterative 的 fast_lower_bound
    
    # 复制 solve_bnb 中的 energy 函数
    def energy_fn(s):
        return energy(s, J, h)
    
    for trial in range(n_trials):
        # 随机决定已固定变量数量
        n_fixed = np.random.randint(1, min(n, 12))  # 最多固定12个（以便暴力枚举剩余）
        fixed_idx = np.random.choice(n, n_fixed, replace=False)
        
        fixed = np.zeros(n, dtype=bool)
        partial_s = np.zeros(n, dtype=np.int8)
        for idx in fixed_idx:
            fixed[idx] = True
            partial_s[idx] = np.random.choice([1, -1])
        
        # 计算 BNB 的 lower_bound（复制代码）
        lb = compute_lower_bound(fixed, partial_s, J, h)
        
        # 真最小值：暴力枚举未固定变量
        unfixed_idx = [i for i in range(n) if not fixed[i]]
        n_unfixed = len(unfixed_idx)
        if n_unfixed > 12:
            continue
        
        true_min = float('inf')
        for bits in product([1, -1], repeat=n_unfixed):
            s_test = partial_s.copy()
            for i, val in zip(unfixed_idx, bits):
                s_test[i] = val
            e = energy(s_test, J, h)
            if e < true_min:
                true_min = e
        
        if lb > true_min + 1e-10:
            errors += 1
            if errors <= 5:
                print(f"  ERROR! lb={lb:.6f} > true_min={true_min:.6f}, gap={lb-true_min:.6f}")
                print(f"    fixed={fixed_idx.tolist()}, unfixed={unfixed_idx}")
                print(f"    partial_s={partial_s}")
    
    print(f"  测试 {n_trials} 次，错误 {errors} 次")
    return errors == 0

def compute_lower_bound(fixed, partial_s, J, h):
    """复制 solve_bnb 中的 lower_bound 函数"""
    n = J.shape[0]
    lb = 0.0
    s_lb = np.ones(n, dtype=np.float64)
    for i in range(n):
        if fixed[i]:
            s_lb[i] = partial_s[i]
        else:
            s_lb[i] = 0
    
    # fixed-fixed
    for i in range(n):
        if fixed[i]:
            lb += h[i] * s_lb[i]
            for j in range(i + 1, n):
                if fixed[j]:
                    lb += J[i, j] * s_lb[i] * s_lb[j]
    
    # unfixed
    for i in range(n):
        if fixed[i]:
            continue
        coeff = h[i] + np.sum(J[i, fixed] * s_lb[fixed])
        lb += -abs(coeff)
        for j in range(i + 1, n):
            if not fixed[j]:
                lb += -abs(J[i, j])
    
    return lb

def compute_lower_bound_v2(fixed, partial_s, J, h):
    """修正版: 更紧的下界 — 取消 unfixed-unfixed 交互的独立松弛，直接处理"""
    n = J.shape[0]
    lb = 0.0
    
    # fixed-fixed 精确
    for i in range(n):
        if fixed[i]:
            lb += h[i] * partial_s[i]
            for j in range(i + 1, n):
                if fixed[j]:
                    lb += J[i, j] * partial_s[i] * partial_s[j]
    
    # 对每个未固定变量单独下界（只算 fixed 相关项）
    for i in range(n):
        if fixed[i]:
            continue
        # linear + fixed-fixed interaction
        coeff = h[i]
        for j in range(n):
            if j == i: continue
            if fixed[j]:
                coeff += J[i, j] * partial_s[j]
        lb += -abs(coeff)
        
        # unfixed-unfixed: -|J[i,j]|
        for j in range(i + 1, n):
            if not fixed[j]:
                lb += -abs(J[i, j])
    
    return lb

def test_bnb_vs_bruteforce(N=15, density=0.3, n_instances=10):
    """BNB 对 N=15 是否能找到精确解"""
    print(f"\n=== 测试 BNB vs 暴力枚举 (N={N}) ===")
    passed = 0
    for seed in range(n_instances):
        np.random.seed(seed)
        J = np.zeros((N, N))
        for i in range(N):
            for j in range(i+1, N):
                if np.random.random() < density:
                    J[i, j] = np.random.randn()
        J = J + J.T
        np.fill_diagonal(J, 0)
        h = np.random.randn(N) * 0.4
        
        # 暴力
        best_s_brute, best_e_brute = brute_force(J, h)
        
        # BNB (solve_bnb_iterative, 容易验证)
        bnb_s, bnb_e, nodes, t = solve_bnb_iterative(J, h, time_limit=3600, verbose=False)
        
        if abs(bnb_e - best_e_brute) < 1e-8:
            passed += 1
            print(f"  seed={seed}: OK  e={best_e_brute:.4f}  nodes={nodes}")
        else:
            print(f"  seed={seed}: FAIL! BNB={bnb_e:.4f} vs BF={best_e_brute:.4f}  nodes={nodes}")
    
    print(f"  通过: {passed}/{n_instances}")
    return passed == n_instances


if __name__ == '__main__':
    print("=== 测试 1: lower_bound 有效性 (N=15, 随机部分赋值) ===")
    np.random.seed(123)
    N = 15
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.3:
                J[i, j] = np.random.randn()
    J = J + J.T
    np.fill_diagonal(J, 0)
    h = np.random.randn(N) * 0.4
    test_lower_bound(J, h, n_trials=2000)
    
    print("\n=== 测试 2: BNB solve_bnb vs 暴力枚举 (N=15, n_instances=10) ===")
    test_bnb_vs_bruteforce(N=15, n_instances=10)
    
    print("\n=== 测试 3: BNB solve_bnb vs 暴力枚举 (N=20, n_instances=5) ===")
    test_bnb_vs_bruteforce(N=20, n_instances=5)
