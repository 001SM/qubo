"""
简化版对比实验：N=1000（SA-v1 vs SA-v4）+ 等待N=100分支定界结果
"""
import sys
import os
import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.append(r'D:\玻色\合并退火')

def fmt_time(seconds):
    if seconds < 60:
        return '%.1fs' % seconds
    elif seconds < 3600:
        return '%d分%d秒' % (seconds // 60, seconds % 60)
    else:
        return '%.1f小时' % (seconds / 3600)

def generate_ising(n, density=0.05, seed=42):
    np.random.seed(seed)
    J = np.zeros((n, n))
    num_edges = int(n * (n - 1) / 2 * density)
    pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    selected = np.random.choice(len(pairs), min(num_edges, len(pairs)), replace=False)
    for idx in selected:
        i, j = pairs[idx]
        J[i, j] = np.random.randn() * 2
    J = J + J.T
    h = np.random.randn(n) * 0.5
    return J, h

def energy(J, h, s):
    return np.sum(J * (np.outer(s, s))) / 2 + np.dot(h, s)

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
results = {'timestamp': timestamp, 'N': 1000, 'methods': {}}

print('=' * 60)
print('N=1000 各SA方法对比')
print('=' * 60)

N = 1000
J, h = generate_ising(N, density=0.05, seed=42)
print('问题规模: N=%d, 密度=0.05' % N)

# --- 短时间标准SA（N*10步，O(N)增量能量）---
print('\n[1/3] 标准SA（短时间退火）...')
sa_sweeps = N * 10  # 1万步
t0 = time.time()
s_sa = np.random.choice([-1, 1], size=N).astype(np.int8)
e_sa = energy(J, h, s_sa)
best_s = s_sa.copy()
best_e = e_sa
# 预计算局部场（O(N^2)一次）
local_fields = h + J.dot(s_sa.astype(float))
for sweep in range(sa_sweeps):
    T = 2.0 * (0.001 / 2.0) ** (sweep / sa_sweeps)
    i = np.random.randint(N)
    old_si = s_sa[i]
    # 增量更新：delta = -2*s_i * local_field_i
    delta_e = -2 * old_si * local_fields[i]
    if delta_e < 0 or np.random.random() < np.exp(-delta_e / T):
        s_sa[i] = -old_si
        e_sa += delta_e
        # 更新局部场（O(N)）
        local_fields += 2.0 * s_sa[i] * J[i, :]
        if e_sa < best_e:
            best_e = e_sa
            best_s = s_sa.copy()
    if sweep % max(1, sa_sweeps // 10) == 0:
        print('  sweep %d/%d: Best E=%.1f, T=%.4f' % (sweep, sa_sweeps, best_e, T))
t_sa = time.time() - t0
print('  标准SA: E=%.1f, 时间=%s' % (best_e, fmt_time(t_sa)))
results['methods']['pure_sa'] = {'energy': float(best_e), 'time': t_sa}

# --- SA-v1 ---
print('\n[2/3] SA-v1（迭代消元）...')
try:
    from sa_iterative_v1 import solve_with_sa_v1
    t0 = time.time()
    s_v1, e_v1, res_v1 = solve_with_sa_v1(h, J, verbose=False)
    t_v1 = time.time() - t0
    n_rounds = len(res_v1.round_records)
    print('  SA-v1: E=%.1f, 时间=%s, 轮数=%d' % (e_v1, fmt_time(t_v1), n_rounds))
    rounds_info = []
    for rr in res_v1.round_records:
        rounds_info.append({
            'round': getattr(rr, 'round_num', getattr(rr, 'round', 0)),
            'n_remaining': getattr(rr, 'n_remaining', 0),
            'best_energy': getattr(rr, 'best_energy', None),
            'fixed_count': getattr(rr, 'n_fixed_this', getattr(rr, 'fixed_count', 0)),
        })
    results['methods']['sa_v1'] = {
        'energy': float(e_v1), 'time': t_v1, 'rounds': n_rounds, 'rounds_info': rounds_info
    }
except Exception as e:
    print('  SA-v1 失败: %s' % e)
    import traceback
    traceback.print_exc()
    results['methods']['sa_v1'] = {'error': str(e)}

# --- SA-v4 ---
print('\n[3/3] SA-v4（迭代消元增强版）...')
try:
    from sa_iterative_v4 import solve_with_sa_v4
    t0 = time.time()
    s_v4, e_v4, res_v4 = solve_with_sa_v4(h, J, verbose=False)
    t_v4 = time.time() - t0
    n_rounds = len(res_v4.round_records)
    print('  SA-v4: E=%.1f, 时间=%s, 轮数=%d' % (e_v4, fmt_time(t_v4), n_rounds))
    rounds_info = []
    for rr in res_v4.round_records:
        rounds_info.append({
            'round': getattr(rr, 'round_num', getattr(rr, 'round', 0)),
            'n_remaining': getattr(rr, 'n_remaining', 0),
            'best_energy': getattr(rr, 'best_energy', None),
            'fixed_count': getattr(rr, 'n_fixed_this', getattr(rr, 'fixed_count', 0)),
        })
    results['methods']['sa_v4'] = {
        'energy': float(e_v4), 'time': t_v4, 'rounds': n_rounds, 'rounds_info': rounds_info
    }
except Exception as e:
    print('  SA-v4 失败: %s' % e)
    import traceback
    traceback.print_exc()
    results['methods']['sa_v4'] = {'error': str(e)}

# --- 计算相对gap ---
energies = [results['methods'][m]['energy'] for m in results['methods'] if 'energy' in results['methods'][m]]
if energies:
    e_best = min(energies)
    for m in results['methods']:
        if 'energy' in results['methods'][m]:
            e = results['methods'][m]['energy']
            results['methods'][m]['gap_vs_best'] = (e - e_best) / max(abs(e_best), 1.0) * 100

print('\n' + '-' * 40)
print('结果汇总:')
for m in results['methods']:
    if 'energy' in results['methods'][m]:
        e = results['methods'][m]['energy']
        t = results['methods'][m]['time']
        g = results['methods'][m].get('gap_vs_best', float('nan'))
        r = results['methods'][m].get('rounds', '-')
        print('  %s: E=%.1f, gap=%.2f%%, 时间=%s, 轮数=%s' % (m, e, g, fmt_time(t), r))

# --- 保存结果 ---
out_path = r'D:\中间产物\exp_v6_N1000_%s.json' % timestamp
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('\n结果已保存: %s' % out_path)

# --- 画图 ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

methods = [m for m in ['pure_sa', 'sa_v1', 'sa_v4'] if m in results['methods'] and 'energy' in results['methods'][m]]

# 图1: 最终能量对比
ax = axes[0, 0]
es = [results['methods'][m]['energy'] for m in methods]
ts = [results['methods'][m]['time'] for m in methods]
xs = range(len(methods))
bars = ax.bar(xs, es, color=['blue', 'green', 'red'][:len(methods)])
ax.set_xticks(xs)
ax.set_xticklabels(methods)
ax.set_ylabel('Energy')
ax.set_title('N=1000: Energy Comparison (lower=better)')
for i, e, t in zip(xs, es, ts):
    ax.text(i, e, '%d\n(%s)' % (int(e), fmt_time(t)), ha='center', va='bottom')

# 图2: SA-v1 收敛曲线
ax = axes[0, 1]
if 'sa_v1' in results['methods'] and 'rounds_info' in results['methods']['sa_v1']:
    ri = results['methods']['sa_v1']['rounds_info']
    if ri:
        x = [r['round'] for r in ri]
        y = [r['best_energy'] for r in ri]
        n = [r['n_remaining'] for r in ri]
        ax.plot(x, y, 'g-o', label='Best Energy')
        ax2 = ax.twinx()
        ax2.plot(x, n, 'g--', alpha=0.5, label='N remaining')
        ax.set_xlabel('Round')
        ax.set_ylabel('Energy')
        ax.set_title('SA-v1 Convergence')

# 图3: SA-v4 收敛曲线
ax = axes[1, 0]
if 'sa_v4' in results['methods'] and 'rounds_info' in results['methods']['sa_v4']:
    ri = results['methods']['sa_v4']['rounds_info']
    if ri:
        x = [r['round'] for r in ri]
        y = [r['best_energy'] for r in ri]
        n = [r['n_remaining'] for r in ri]
        ax.plot(x, y, 'r-o', label='Best Energy')
        ax2 = ax.twinx()
        ax2.plot(x, n, 'r--', alpha=0.5, label='N remaining')
        ax.set_xlabel('Round')
        ax.set_ylabel('Energy')
        ax.set_title('SA-v4 Convergence')

# 图4: 时间&能量对比散点图
ax = axes[1, 1]
for m in methods:
    mi = results['methods'][m]
    ax.scatter(mi['time'], mi['energy'], s=200, label=m)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Energy')
ax.set_title('Time vs Energy (Pareto analysis)')
ax.grid(True)
ax.legend()

plt.tight_layout()
fig_path = out_path.replace('.json', '.png')
plt.savefig(fig_path, dpi=150)
plt.close()
print('图已保存: %s' % fig_path)
