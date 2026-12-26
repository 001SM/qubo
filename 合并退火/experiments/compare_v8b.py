"""
N=1000 对比实验 v8b：Pure-SA vs SA-v1 vs SA-v4
投票次数已减少，应该大幅提速
"""
import sys
sys.path.insert(0, r'D:\玻色\合并退火')

import time
import json
import numpy as np
from datetime import datetime

# 自己写 Ising 能量函数
def ising_energy(J, h, s):
    """E = sum_ij J_ij s_i s_j + sum_i h_i s_i"""
    return float(s @ J @ s + h @ s)

# 生成随机 Ising 问题
def gen_ising(N, density=0.05, seed=42):
    np.random.seed(seed)
    h = np.random.randn(N) * 0.5
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn()
    J = J + J.T
    return h, J

from sa_iterative_v1 import solve_with_sa_v1
from sa_iterative_v4 import solve_with_sa_v4

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
N = 1000
print('='*60)
print('N=%d 对比实验 v8b' % N)
print('='*60)

# 生成问题
print('\n生成随机 Ising 问题 (N=%d, density=0.05)...' % N)
h, J = gen_ising(N, seed=42)

results = {'timestamp': timestamp, 'N': N, 'methods': {}}

# --- 1. Pure-SA（增量能量更新）---
print('\n[1/3] Pure-SA（增量能量更新，N*100步）...')
sa_steps = N * 100
t0 = time.time()
s_sa = np.random.choice([-1, 1], size=N).astype(np.int8)
e_sa = ising_energy(J, h, s_sa)
best_s = s_sa.copy()
best_e = e_sa
local_fields = h + J.dot(s_sa.astype(float))
for step in range(sa_steps):
    T = 2.0 * (0.001 / 2.0) ** (step / sa_steps)
    i = np.random.randint(N)
    old_si = s_sa[i]
    delta_e = -2 * old_si * local_fields[i]
    if delta_e < 0 or np.random.random() < np.exp(-delta_e / T):
        s_sa[i] = -old_si
        e_sa += delta_e
        local_fields += 2.0 * s_sa[i] * J[i, :]
        if e_sa < best_e:
            best_e = e_sa
            best_s = s_sa.copy()
    if step % (sa_steps // 10) == 0:
        print('  step %d/%d: Best E=%.1f' % (step, sa_steps, best_e))
t_pure = time.time() - t0
print('  Pure-SA: E=%.1f, 时间=%.2fs' % (best_e, t_pure))
results['methods']['pure_sa'] = {'energy': float(best_e), 'time': t_pure}

# --- 2. SA-v1（投票次数=5）---
print('\n[2/3] SA-v1（投票次数=5）...')
t0 = time.time()
s_v1, e_v1, res_v1 = solve_with_sa_v1(h, J, verbose=True)
t_v1 = time.time() - t0
print('  SA-v1: E=%.1f, 时间=%.2fs, 轮数=%d' % (e_v1, t_v1, len(res_v1.round_records)))
results['methods']['sa_v1'] = {'energy': float(e_v1), 'time': t_v1, 'rounds': len(res_v1.round_records)}

# --- 3. SA-v4（最大投票次数=20）---
print('\n[3/3] SA-v4（最大投票次数=20）...')
t0 = time.time()
s_v4, e_v4, res_v4 = solve_with_sa_v4(h, J, verbose=True)
t_v4 = time.time() - t0
print('  SA-v4: E=%.1f, 时间=%.2fs, 轮数=%d' % (e_v4, t_v4, len(res_v4.round_records)))
results['methods']['sa_v4'] = {'energy': float(e_v4), 'time': t_v4, 'rounds': len(res_v4.round_records)}

# 保存结果
out_path = r'D:\中间产物\compare_v8b_%s.json' % timestamp
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('\n结果已保存: %s' % out_path)

# 打印对比
print('\n' + '='*60)
print('结果汇总 (N=%d):' % N)
print('='*60)
methods = results['methods']
for name in ['pure_sa', 'sa_v1', 'sa_v4']:
    d = methods[name]
    print('%s: E=%.1f, 时间=%.2fs' % (name, d['energy'], d['time']))
print('='*60)
