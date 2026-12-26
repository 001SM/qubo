"""
小规模测试 N=50：Pure-SA vs SA-v4 vs SA-v5
全部统一到 QUBO 格式 (0/1)，苹果比苹果
"""
import sys
sys.path.insert(0, r'D:\玻色\合并退火')

import time
import numpy as np

def qubo_energy(J, h, x):
    """QUBO能量: E = x^T J x + h^T x, x ∈ {0,1}"""
    return float(x @ J @ x + h @ x)

def gen_qubo(N, density=0.2, seed=42):
    np.random.seed(seed)
    h = np.random.randn(N) * 0.5
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn()
    J = J + J.T
    return h, J

from sa_iterative_v4 import solve_with_sa_v4
from sa_iterative_v5 import solve_with_sa_v5

N = 50
print('='*55)
print('小规模测试 N=%d (QUBO格式 0/1)' % N)
print('='*55)

h, J = gen_qubo(N, seed=42)

# --- Pure-SA (QUBO 0/1 格式, 增量更新) ---
print('\n[1/3] Pure-SA (QUBO 0/1)...')
sa_steps = N * 5000  # 25万步
t0 = time.time()
x = np.random.randint(0, 2, N).astype(np.int8)
e = qubo_energy(J, h, x)
best_x = x.copy()
best_e = e
# 预计算局部场: lf_i = h_i + Σ_j J_ij * x_j
local_fields = h + J.dot(x.astype(float))
for step in range(sa_steps):
    T = 2.0 * (0.001 / 2.0) ** (step / sa_steps)
    i = np.random.randint(N)
    xi_old = x[i]
    # QUBO翻转: x_i → 1-x_i, ΔE = (1-2*x_i) * lf_i
    delta = (1 - 2*xi_old) * local_fields[i]
    if delta < 0 or np.random.random() < np.exp(-delta / T):
        x[i] = 1 - xi_old
        e += delta
        # 更新局部场: lf_j += J_ji * (x_i_new - x_i_old)
        local_fields += J[i, :] * (x[i] - xi_old)
        if e < best_e:
            best_e = e
            best_x = x.copy()
t_pure = time.time() - t0
pure_e = best_e
print('  E=%.4f, 时间=%.3fs' % (pure_e, t_pure))

# --- SA-v4 ---
print('\n[2/3] SA-v4...')
t0 = time.time()
s_v4, e_v4, res_v4 = solve_with_sa_v4(h, J, verbose=True)
t_v4 = time.time() - t0
gap_v4 = (e_v4 - pure_e) / abs(pure_e) * 100
print('  E=%.4f, Gap=%+.2f%%, 时间=%.3fs, 轮数=%d' % (e_v4, gap_v4, t_v4, len(res_v4.round_records)))

# --- SA-v5 ---
print('\n[3/3] SA-v5...')
t0 = time.time()
s_v5, e_v5, res_v5 = solve_with_sa_v5(h, J, verbose=True, max_iter=20, conf_thresh_init=0.95)
t_v5 = time.time() - t0
gap_v5 = (e_v5 - pure_e) / abs(pure_e) * 100
print('  E=%.4f, Gap=%+.2f%%, 时间=%.3fs, 轮数=%d' % (e_v5, gap_v5, t_v5, len(res_v5.round_records)))

# 汇总
print('\n' + '='*55)
print('汇总 (N=%d, QUBO格式):' % N)
print('='*55)
print('Pure-SA:  E=%.4f  时间=%.3fs' % (pure_e, t_pure))
print('SA-v4:    E=%.4f  Gap=%+.2f%%  时间=%.3fs  轮数=%d' % (e_v4, gap_v4, t_v4, len(res_v4.round_records)))
print('SA-v5:    E=%.4f  Gap=%+.2f%%  时间=%.3fs  轮数=%d' % (e_v5, gap_v5, t_v5, len(res_v5.round_records)))

# 变量一致率
match_v4 = np.mean(s_v4 == best_x) * 100
match_v5 = np.mean(s_v5 == best_x) * 100
print('\n变量赋值与Pure-SA一致率:')
print('SA-v4: %.0f%% (%d/%d)' % (match_v4, int(match_v4/100*N), N))
print('SA-v5: %.0f%% (%d/%d)' % (match_v5, int(match_v5/100*N), N))
print('='*55)
