"""
N=1000 对比实验 v8：Pure-SA vs SA-v1 vs SA-v4 vs SA-v5
SA-v1/v4 投票次数已减少（5次和20次），应该大幅提速
"""
import sys
sys.path.insert(0, r'D:\玻色\合并退火')

import time
import json
import numpy as np
from datetime import datetime

# 自己写 Ising 能量函数
def ising_energy(J, h, s):
    """Ising 模型能量: E = sum_ij J_ij s_i s_j + sum_i h_i s_i"""
    return float(s @ J @ s + h @ s)

# 生成随机 Ising 问题
def generate_ising(N, density=0.05, seed=42):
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
from sa_iterative_v5 import solve_with_sa_v5

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
N = 1000
print('='*60)
print('N=%d 对比实验 v8 (投票次数已减少)' % N)
print('='*60)

# 生成问题
print('\n生成随机 Ising 问题 (N=%d, density=0.05)...' % N)
np.random.seed(42)
linear = np.random.randn(N) * 0.5
quadratic = np.zeros((N, N))
for i in range(N):
    for j in range(i+1, N):
        if np.random.random() < 0.05:
            quadratic[i, j] = np.random.randn()
quadratic = quadratic + quadratic.T

results = {'timestamp': timestamp, 'N': N, 'methods': {}}

# --- 1. Pure-SA（增量能量更新）---
print('\n[1/4] Pure-SA（增量能量更新，N*100步）...')
sa_steps = N * 100  # 10万步
t0 = time.time()
s_sa = np.random.choice([-1, 1], size=N).astype(np.int8)
e_sa = ising_energy(quadratic, linear, s_sa)
best_s = s_sa.copy()
best_e = e_sa
local_fields = linear + quadratic.dot(s_sa.astype(float))
for step in range(sa_steps):
    T = 2.0 * (0.001 / 2.0) ** (step / sa_steps)
    i = np.random.randint(N)
    old_si = s_sa[i]
    delta_e = -2 * old_si * local_fields[i]
    if delta_e < 0 or np.random.random() < np.exp(-delta_e / T):
        s_sa[i] = -old_si
        e_sa += delta_e
        local_fields += 2.0 * s_sa[i] * quadratic[i, :]
        if e_sa < best_e:
            best_e = e_sa
            best_s = s_sa.copy()
    if step % (sa_steps // 10) == 0:
        print('  step %d/%d: Best E=%.1f, T=%.4f' % (step, sa_steps, best_e, T))
t_pure = time.time() - t0
print('  Pure-SA: E=%.1f, 时间=%.2fs' % (best_e, t_pure))
results['methods']['pure_sa'] = {'energy': float(best_e), 'time': t_pure}

# --- 2. SA-v1（投票次数已改为5次）---
print('\n[2/4] SA-v1（投票次数=5）...')
t0 = time.time()
s_v1, e_v1, res_v1 = solve_with_sa_v1(linear, quadratic, verbose=True)
t_v1 = time.time() - t0
print('  SA-v1: E=%.1f, 时间=%.2fs, 轮数=%d' % (e_v1, t_v1, len(res_v1.round_records)))
results['methods']['sa_v1'] = {'energy': float(e_v1), 'time': t_v1, 'rounds': len(res_v1.round_records)}

# --- 3. SA-v4（最大投票次数已改为20）---
print('\n[3/4] SA-v4（最大投票次数=20）...')
t0 = time.time()
s_v4, e_v4, res_v4 = solve_with_sa_v4(linear, quadratic, verbose=True)
t_v4 = time.time() - t0
print('  SA-v4: E=%.1f, 时间=%.2fs, 轮数=%d' % (e_v4, t_v4, len(res_v4.round_records)))
results['methods']['sa_v4'] = {'energy': float(e_v4), 'time': t_v4, 'rounds': len(res_v4.round_records)}

# --- 4. SA-v5（固定数量+高置信度）---
print('\n[4/4] SA-v5（固定数量+高置信度95%）...')
t0 = time.time()
s_v5, e_v5, res_v5 = solve_with_sa_v5(linear, quadratic, verbose=True, max_iter=50, conf_thresh_init=0.95)
t_v5 = time.time() - t0
print('  SA-v5: E=%.1f, 时间=%.2fs, 轮数=%d' % (e_v5, t_v5, len(res_v5.round_records)))
results['methods']['sa_v5'] = {'energy': float(e_v5), 'time': t_v5, 'rounds': len(res_v5.round_records)}

# 保存结果
out_path = r'D:\中间产物\compare_v8_%s.json' % timestamp
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('\n结果已保存: %s' % out_path)

# 打印对比
print('\n' + '='*60)
print('结果汇总 (N=%d):' % N)
print('='*60)
methods = results['methods']
pure_e = methods['pure_sa']['energy']
for name in ['pure_sa', 'sa_v1', 'sa_v4', 'sa_v5']:
    d = methods[name]
    gap = (d['energy'] - pure_e) / abs(pure_e) * 100 if name != 'pure_sa' else 0
    print('%s: E=%.1f, Gap=%+.2f%%, 时间=%.2fs' % (name, d['energy'], gap, d['time']))
print('='*60)
