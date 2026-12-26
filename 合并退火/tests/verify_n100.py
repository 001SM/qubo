"""
核实 BNB 和 SA 的 QUBO 能量差异 —— 用同一 h,J 分别算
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

def qubo_ising_constant(h, J):
    """QUBO = Ising + constant, 通过代数转换得到的偏移量"""
    C = np.sum(J) / 4.0  # 2 * sum_{i<j} Q_ij / 4 = sum_{i<j} Q_ij / 2.  hmm wait.
    # QUBO: E(x) = x^T J x + h^T x
    # Ising (s in {-1,+1}): x = (s+1)/2
    # E(x) = (s+1)/2 · J · (s+1)/2 + h · (s+1)/2
    #       = (1/4) s·J·s + (1/4)(s·J·1 + 1·J·s) + (1/4)1·J·1 + (1/2)h·s + (1/2)h·1
    # 注意 J 对称，1 是全1向量
    # (1/4)(s·J·1 + 1·J·s) = (1/4)(2 * s·J·1) = (1/2) s·(J·1) = (1/2) sum_i s_i sum_j J_ij
    # 因为 J 对角线为0，sum_j J_ij = np.sum(J, axis=1)[i]
    ones = np.ones(len(h))
    Q = J  # 二次项矩阵
    const1 = np.sum(Q) / 4.0       # (1/4) 1·J·1，即所有元素之和/4
    const2 = np.sum(h) / 2.0        # (1/2) h·1
    constant = const1 + const2
    # Ising J: J_iising = Q/4
    # Ising h: h_iising = (1/2) * (J·1)_i + (1/2) h_i = Q行和/4 + h/2... 
    # 不对，从上面推导:
    # (1/2) s·J·1 ... 项中，对 s_i 的系数是 (1/2) sum_j Q_ij = np.sum(Q, axis=1)[i] / 2
    # 还有 (1/2)h·s项，系数是 h_i/2
    # 所以 Ising h_i = (1/2) sum_j Q_ij + (1/2) h_i
    # 这与脚本中的 h_ising = np.sum(J, axis=1)/4.0 + h/2.0 不同！
    # 脚本中: h_ising = sum(Q, axis=1)/4 + h/2 = sum(Q, axis=1)/(2*2) + h/2? 不，/4 + /2
    # 我的推导: h_ising = sum(Q, axis=1)/2 + h/2
    # 差异就在这里！脚本中除以4而非除以2！
    return constant

h, J = generate_problem(100, density=0.15, seed=42)
print(f"h range: [{h.min():.4f}, {h.max():.4f}]")
print(f"J nonzeros: {np.count_nonzero(J)} / {100*100}")

# === 1. 经典SA 结果 ===
from sa_iterative_v4 import solve_with_sa_v4
bits_sa, energy_sa, result_sa = solve_with_sa_v4(h, J, verbose=False)
e_sa = qubo_energy(bits_sa, h, J)
print(f"\n=== 经典SA ===")
print(f"bits (0/1): {bits_sa}")
print(f"SA内部返回能量: {energy_sa:.4f}")
print(f"qubo_energy验证: {e_sa:.4f}")
print(f"能量一致: {abs(energy_sa - e_sa) < 1e-8}")
print(f"结果轮数: {len(result_sa.round_records)}")

# === 2. BNB 结果（从日志已知 best_s） ===
# BNB 日志: 最优解 s = [1, 1, -1, -1, 1, 1, ...]
best_s = np.array([ 1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1,  1,  1, -1,
                     1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1,  1, -1, -1,
                     1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1, -1,
                     1,  1,  1,  1, -1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1,  1,
                     1,  1,  1, -1])

x_bnb = (best_s + 1) // 2  # {-1,+1} → {0,1}
e_bnb = qubo_energy(x_bnb, h, J)
print(f"\n=== BNB (从日志解反算) ===")
print(f"x_bnb (0/1): {x_bnb}")
print(f"qubo_energy: {e_bnb:.4f}")
print(f"BNB日志报告的QUBO: -277.6125")

# === 3. 直接对比 ===
print(f"\n=== 对比 ===")
print(f"SA bits: {bits_sa}")
print(f"BNB x:   {x_bnb}")
print(f"bits一致: {np.array_equal(bits_sa, x_bnb)}")
print(f"SA QUBO: {e_sa:.4f}")
print(f"BNB QUBO: {e_bnb:.4f}")
print(f"SA能量 <= BNB能量 (SA不应比精确解好): {e_sa <= e_bnb + 1e-8}")

# === 4. 检查 SA 的 bits 是不是 {-1,+1} 格式被误当作 {0,1}  ===
bits_sa_signed = 2 * bits_sa - 1  # 假设 bits_sa 实际是 {0,1} 但被内部用了某种转换
# 先确认 bits_sa 确实包含 0 和 1
print(f"\nSA bits 唯一值: {np.unique(bits_sa)}")

# === 5. 验证 Ising 转换常数 ===
J_ising = J / 4.0
h_ising = np.sum(J, axis=1) / 4.0 + h / 2.0

# 用转换公式验证
s = best_s  # {-1,+1}
e_ising_from_s = float(s @ J_ising @ s + h_ising @ s)
print(f"\n=== Ising 验证 ===")
print(f"从 s 反算 Ising 能量: {e_ising_from_s:.4f}")
print(f"BNB 日志 Ising 能量: -196.7995")

# 用 QUBO 公式从 s 直接推
x_check = (s + 1) // 2
e_qubo_from_s = qubo_energy(x_check, h, J)
print(f"从 s→x 反算 QUBO: {e_qubo_from_s:.4f}")

# 验证 Ising + constant = QUBO
ones = np.ones(len(h))
const_qubo_to_ising = np.sum(J) / 4.0 + np.sum(h) / 2.0
e_qubo_from_ising = e_ising_from_s + const_qubo_to_ising
print(f"Ising + 常数(=sum(J)/4+sum(h)/2): {e_qubo_from_ising:.4f}")
print(f"常数项 = {const_qubo_to_ising:.4f}")
