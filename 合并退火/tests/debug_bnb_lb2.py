"""
精确定位 lower_bound 哪个部分算错了
"""
import sys, os
sys.path.insert(0, r'D:\玻色\合并退火\experiments')

import numpy as np
from itertools import product

np.random.seed(12345)

N = 10
J = np.zeros((N, N))
for i in range(N):
    for j in range(i+1, N):
        if np.random.random() < 0.3:
            J[i, j] = np.random.randn()
J = J + J.T
np.fill_diagonal(J, 0)
h = np.random.randn(N) * 0.5

def energy(s):
    s2 = s.astype(np.float64)
    return float(np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))

# 随机选 3 个固定变量
fixed_idx = [3, 5, 7]  # 固定三个，剩下 7 个未固定
fixed = np.zeros(N, dtype=bool)
partial_s = np.ones(N, dtype=np.int8)
for idx in fixed_idx:
    fixed[idx] = True
    partial_s[idx] = np.random.choice([1, -1])

unfixed = [i for i in range(N) if not fixed[i]]

# 暴力枚举未固定变量
true_min = float('inf')
true_min_s = None
for bits in product([1, -1], repeat=len(unfixed)):
    s_test = partial_s.copy()
    for i, val in zip(unfixed, bits):
        s_test[i] = val
    e = energy(s_test)
    if e < true_min:
        true_min = e
        true_min_s = s_test

# ----- BNB lower_bound 实现 -----
def bnb_lower_bound(fixed, partial_s):
    n = N
    lb = 0.0
    s_lb = np.ones(n, dtype=np.float64)
    for i in range(n):
        if fixed[i]:
            s_lb[i] = partial_s[i]
        else:
            s_lb[i] = 0

    # fixed-fixed + fixed h
    for i in range(n):
        if fixed[i]:
            lb += h[i] * s_lb[i]
            for j in range(i + 1, n):
                if fixed[j]:
                    lb += J[i, j] * s_lb[i] * s_lb[j]

    # unfixed contributions
    for i in range(n):
        if fixed[i]:
            continue
        coeff = h[i] + np.sum(J[i, fixed] * s_lb[fixed])
        lb += -abs(coeff)
        for j in range(i + 1, n):
            if not fixed[j]:
                lb += -abs(J[i, j])
    return lb

lb_bnb = bnb_lower_bound(fixed, partial_s)

# ----- 逐步计算分解 -----
print(f"=== 下界分解 ===")
print(f"固定变量: {[i for i in range(N) if fixed[i]]}, 取值: {partial_s[fixed]}")
print(f"未固定: {unfixed}")
print()

# Part 1: fixed-fixed + fixed h exact
part1 = 0.0
for i in range(N):
    if fixed[i]:
        part1 += h[i] * partial_s[i]
        for j in range(i+1, N):
            if fixed[j]:
                part1 += J[i, j] * partial_s[i] * partial_s[j]
print(f"Part1 (fixed exact): {part1:.6f}")

# Part 2: unfixed linear + fixed interaction
part2 = 0.0
for i in range(N):
    if fixed[i]: continue
    a = h[i] + np.sum(J[i, fixed] * partial_s[fixed])
    part2 += -abs(a)
    print(f"  unfixed[{i}]: coeff_a = {a:.6f}, -|a| = {-abs(a):.6f}")
print(f"Part2 (unfixed linear): {part2:.6f}")

# Part 3: unfixed-unfixed
part3 = 0.0
for i in range(N):
    if fixed[i]: continue
    for j in range(i+1, N):
        if not fixed[j]:
            part3 += -abs(J[i, j])
print(f"Part3 (unfixed-unfixed -|J|): {part3:.6f}")

lb_total = part1 + part2 + part3
print(f"\nBNB lb total: {lb_total:.6f}")
print(f"True min:     {true_min:.6f}")
print(f"Error (lb - true_min): {lb_total - true_min:.6f}")
print(f"Valid? {lb_total <= true_min + 1e-10}")

# 验证: 对 true_min_s 逐项计算
print(f"\n=== 真最优解分解 ===")
print(f"真最优解: {true_min_s}")
e_true = energy(true_min_s)
print(f"总能量: {e_true:.6f}")

# 用部分和验证
# fixed exact
fixed_exact = 0.0
for i in range(N):
    if fixed[i]:
        fixed_exact += h[i] * true_min_s[i]
        for j in range(i+1, N):
            if fixed[j]:
                fixed_exact += J[i, j] * true_min_s[i] * true_min_s[j]
print(f"  fixed exact: {fixed_exact:.6f}")

# unfixed linear + fixed
unf_lin = 0.0
for i in unfixed:
    a = h[i]
    for j in range(N):
        if fixed[j]:
            a += J[i, j] * true_min_s[j]
    unf_lin += a * true_min_s[i]
print(f"  unfixed linear+fixed: {unf_lin:.6f}")

# unfixed-unfixed
unf_unf = 0.0
for i in unfixed:
    for j in unfixed:
        if i < j:
            unf_unf += J[i, j] * true_min_s[i] * true_min_s[j]
print(f"  unfixed-unfixed: {unf_unf:.6f}")

print(f"  sum: {fixed_exact + unf_lin + unf_unf:.6f}")
