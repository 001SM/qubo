"""
深入核实：SA是否改变了问题实例？SA解的Ising能量是多少？
"""
import sys, os
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\experiments')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

import numpy as np

def generate_problem(N, density=0.15, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4
    return h, J

def qubo_energy(bits, h, J):
    return float(bits @ J @ bits + h @ bits)

# 用已知解验证
h, J = generate_problem(100, density=0.15, seed=42)

# BNB解 (从日志)
bnn_s = np.array([ 1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1,  1,  1, -1,
                    1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1,  1, -1, -1,
                    1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1, -1,
                    1,  1,  1,  1, -1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1,  1,
                    1,  1,  1, -1])
bnn_x = (bnn_s + 1) // 2
bnn_qubo = qubo_energy(bnn_x, h, J)

# SA解 (从日志)
sa_bits = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0,
                     1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0,
                     1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0,
                     1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                     1, 1, 1, 0])
sa_qubo = qubo_energy(sa_bits, h, J)

# 转到Ising空间比较（与 solve_bnb 0.5*s^T J s + h*s 一致）
J_ising = J / 2.0
h_ising = np.sum(J, axis=1) / 2.0 + h / 2.0

def ising_energy(s):
    s2 = s.astype(np.float64)
    return float(0.5 * s2 @ J_ising @ s2 + h_ising @ s2)

sa_s = 2 * sa_bits - 1  # {0,1} -> {-1,+1}
sa_ising = ising_energy(sa_s)
bnn_ising = ising_energy(bnn_s)

print(f"=== 同一个 h,J 上的两种解 ===")
print(f"BNB Ising: {bnn_ising:.4f}  (日志报告: -196.7995)")
print(f"SA  Ising: {sa_ising:.4f}")
print(f"BNB QUBO:  {bnn_qubo:.4f}")
print(f"SA  QUBO:  {sa_qubo:.4f}")
print()

# 差异
print(f"=== 差异 ===")
print(f"SA Ising < BNB Ising: {sa_ising < bnn_ising}")
print(f"差值: {sa_ising - bnn_ising:.4f}")

# 验证: Ising + 常数 = QUBO?
ones = np.ones(100)
const = np.sum(J) / 4.0 + np.sum(h) / 2.0
print(f"\nQUBO = Ising + const: const = {const:.4f}")
print(f"BNB: {bnn_ising:.4f} + {const:.4f} = {bnn_ising + const:.4f} (QUBO: {bnn_qubo:.4f})")
print(f"SA:  {sa_ising:.4f} + {const:.4f} = {sa_ising + const:.4f} (QUBO: {sa_qubo:.4f})")

# === 核心检验：SA v4内部有没有改动h,J ===
np.random.seed(42)
h2, J2 = generate_problem(100, density=0.15, seed=42)

# 在调用前复制
h_before = h2.copy()
J_before = J2.copy()

from sa_iterative_v4 import solve_with_sa_v4
bits2, energy2, result2 = solve_with_sa_v4(h2, J2, verbose=False)

print(f"\n=== SA v4 是否修改了输入 h,J ===")
print(f"h 被修改: {not np.allclose(h_before, h2)}")
print(f"J 被修改: {not np.allclose(J_before, J2)}")
print(f"h diff max: {np.abs(h_before - h2).max():.2e}")
print(f"J diff max: {np.abs(J_before - J2).max():.2e}")

# === 穷举验证: 在SA解附近局部搜索，看能不能改进 ===
# 对所有邻居（单变量翻转），计算Ising能量
print(f"\n=== 局部搜索: SA解的单变量翻转邻居 ===")
sa_ising = ising_energy(sa_s)
improvements = 0
best_neighbor_e = sa_ising
for i in range(100):
    s_test = sa_s.copy()
    s_test[i] = -s_test[i]
    e_test = ising_energy(s_test)
    if e_test < best_neighbor_e:
        best_neighbor_e = e_test
    if e_test < sa_ising - 1e-8:
        improvements += 1
print(f"SA解改进邻居数: {improvements}")
print(f"最优邻居Ising能量: {best_neighbor_e:.4f}")
print(f"SA是局部最优: {improvements == 0}")
