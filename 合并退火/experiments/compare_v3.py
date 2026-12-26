"""
对比验证 v3：逐步验证
第一步：N=20 暴力穷举求精确解，对比各方法变量准确率
能量函数统一：E = 0.5 * s^T*J*s + h^T*s
"""

import sys, time, json
import numpy as np
from itertools import product

sys.path.append('D:\\玻色\\合并退火')

from sa_iterative_v1 import solve_with_sa_v1
from sa_iterative_v4 import solve_with_sa_v4

OUTPUT_DIR = 'D:\\中间产物'

# ========== 统一能量函数 ==========
def ising_energy(s, J, h):
    """Ising 标准能量：E = 0.5 * s^T * J * s + h^T * s"""
    s2 = s.astype(np.float64)
    return 0.5 * float(np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))

# ========== 暴力穷举 ==========
def brute_force(J, h):
    n = J.shape[0]
    best_s = None
    best_e = float('inf')
    for bits in product([-1, 1], repeat=n):
        s = np.array(bits, dtype=np.int8)
        e = ising_energy(s, J, h)
        if e < best_e - 1e-12:
            best_e = e
            best_s = s.copy()
    return best_s, best_e

# ========== 标准SA（时间限制） ==========
def solve_pure_sa_timed(J, h, max_time_sec=60, seed=None):
    if seed is not None:
        np.random.seed(seed)
    n = J.shape[0]
    s = np.ones(n, dtype=np.int8)
    for i in range(n):
        s[i] = 1 if np.random.random() < 0.5 else -1
    best_s = s.copy()
    best_e = ising_energy(s, J, h)
    t0 = time.time()
    sweep = 0
    T_start, T_end = 5.0, 0.001
    while True:
        elapsed = time.time() - t0
        if elapsed >= max_time_sec:
            break
        progress = min(1.0, elapsed / max_time_sec)
        T = T_start * ((T_end / T_start) ** progress)
        i = np.random.randint(n)
        delta = 2 * s[i] * (h[i] + np.sum(J[i, :] * s) - J[i, i] * s[i])
        if delta < 0 or np.random.random() < np.exp(-delta / max(T, 1e-12)):
            s[i] = -s[i]
            e = ising_energy(s, J, h)
            if e < best_e:
                best_e = e
                best_s = s.copy()
        sweep += 1
    return best_s, best_e, sweep

# ========== 生成 Ising 问题 ==========
def generate_ising(n, density=0.3, seed=42):
    np.random.seed(seed)
    J = np.zeros((n, n))
    n_edges = int(n * (n - 1) * density / 2)
    pairs = set()
    while len(pairs) < n_edges:
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        if i != j:
            key = (min(i, j), max(i, j))
            if key not in pairs:
                pairs.add(key)
    for (i, j) in pairs:
        val = (np.random.rand() - 0.5) * 2.0
        J[i, j] = val
        J[j, i] = val
    h = (np.random.rand(n) - 0.5) * 1.0
    return J, h

# ========== 主实验：N=20 ==========
n = 20
density = 0.3
seed = 42

print("===== N=%d, density=%.1f, seed=%d =====" % (n, density, seed))
J, h = generate_ising(n, density, seed)

# 1. 暴力穷举求精确解
print("\n[1/4] 暴力穷举 (2^%d = %d 种组合)..." % (n, 2**n))
t0 = time.time()
s_exact, e_exact = brute_force(J, h)
t_exact = time.time() - t0
print("  精确解: energy=%.6f, 时间=%.2fs" % (e_exact, t_exact))

# 2. SA-v1
print("\n[2/4] SA-v1 (iterative, q=100)...")
t0 = time.time()
s_v1, e_v1_raw, res_v1 = solve_with_sa_v1(h, J, verbose=False)
t_v1 = time.time() - t0
s_v1_spin = 2 * np.asarray(s_v1, dtype=np.int8) - 1
e_v1 = ising_energy(s_v1_spin, J, h)
acc_v1 = float(np.mean(s_v1_spin == s_exact))
gap_v1 = (e_v1 - e_exact) / max(abs(e_exact), 1.0) * 100
print("  SA-v1:  energy=%.6f (raw=%.6f), gap=%+.2f%%, acc=%.2f%%, time=%.2fs" % (e_v1, e_v1_raw, gap_v1, acc_v1*100, t_v1))

# 3. 标准 SA (10x time)
sa_timeout = min(120, max(10, t_v1 * 10))
print("\n[3/4] Pure SA (%.1fs = 10x v1)..." % sa_timeout)
t0 = time.time()
s_pure, e_pure, sweeps = solve_pure_sa_timed(J, h, max_time_sec=sa_timeout, seed=seed)
t_pure = time.time() - t0
acc_pure = float(np.mean(s_pure == s_exact))
gap_pure = (e_pure - e_exact) / max(abs(e_exact), 1.0) * 100
print("  Pure SA: energy=%.6f, gap=%+.2f%%, acc=%.2f%%, time=%.2fs, sweeps=%d" % (e_pure, gap_pure, acc_pure*100, t_pure, sweeps))

# 4. SA-v4
print("\n[4/4] SA-v4 (iterative enhanced)...")
t0 = time.time()
s_v4, e_v4_raw, res_v4 = solve_with_sa_v4(h, J, verbose=False)
t_v4 = time.time() - t0
s_v4_spin = 2 * np.asarray(s_v4, dtype=np.int8) - 1
e_v4 = ising_energy(s_v4_spin, J, h)
acc_v4 = float(np.mean(s_v4_spin == s_exact))
gap_v4 = (e_v4 - e_exact) / max(abs(e_exact), 1.0) * 100
print("  SA-v4:  energy=%.6f (raw=%.6f), gap=%+.2f%%, acc=%.2f%%, time=%.2fs" % (e_v4, e_v4_raw, gap_v4, acc_v4*100, t_v4))

# 汇总
print("\n===== 汇总 (N=%d) =====" % n)
print("  精确解 energy = %.6f" % e_exact)
print("  %-20s %12s %10s %12s %8s" % ("Method", "Energy", "gap(%)", "VarAcc(%)", "Time(s)"))
print("  " + "-" * 75)
print("  %-20s %+12.6f %+10.2f %12.2f %8.2f" % ("Exact (brute)", e_exact, 0.0, 100.0, t_exact))
print("  %-20s %+12.6f %+10.2f %12.2f %8.2f" % ("Pure SA (10x)", e_pure, gap_pure, acc_pure*100, t_pure))
print("  %-20s %+12.6f %+10.2f %12.2f %8.2f" % ("SA-v1", e_v1, gap_v1, acc_v1*100, t_v1))
print("  %-20s %+12.6f %+10.2f %12.2f %8.2f" % ("SA-v4", e_v4, gap_v4, acc_v4*100, t_v4))

# 保存
import os
result = {
    'n': n,
    'density': density,
    'seed': seed,
    'exact_energy': e_exact,
    'pure_sa': {'energy': e_pure, 'gap_pct': gap_pure, 'accuracy': acc_pure, 'time': t_pure},
    'sa_v1':   {'energy': e_v1,   'gap_pct': gap_v1,   'accuracy': acc_v1,   'time': t_v1},
    'sa_v4':   {'energy': e_v4,   'gap_pct': gap_v4,   'accuracy': acc_v4,   'time': t_v4},
}
timestamp = time.strftime('%Y%m%d_%H%M%S')
out_path = os.path.join(OUTPUT_DIR, 'compare_v3_' + timestamp + '.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print("\n  结果已保存: " + out_path)
print("  Done.")
