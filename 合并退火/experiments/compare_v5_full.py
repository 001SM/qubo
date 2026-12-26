"""
N=1000 全方法对比：Pure-SA vs SA-v1 vs SA-v4 vs SA-v5
插桩采集：时间、能量、每轮收敛曲线
输出：JSON + 4图对比
"""
import sys, os, time, json, traceback
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, r'D:\玻色\合并退火')

def fmt_time(s):
    if s < 60: return '%.1fs' % s
    if s < 3600: return '%dm%ds' % (s//60, s%60)
    return '%.1fh' % (s/3600)

def generate_ising(n, density=0.05, seed=42):
    np.random.seed(seed)
    J = np.zeros((n, n))
    num_edges = int(n * (n-1) / 2 * density)
    pairs = [(i,j) for i in range(n) for j in range(i+1, n)]
    selected = np.random.choice(len(pairs), min(num_edges, len(pairs)), replace=False)
    for idx in selected:
        i, j = pairs[idx]
        J[i, j] = np.random.randn() * 2
    J = J + J.T
    h = np.random.randn(n) * 0.5
    return J, h

def energy(J, h, s):
    return float(np.sum(J * np.outer(s, s)) / 2 + np.dot(h, s))

def extract_rounds(res):
    rounds = []
    for rr in res.round_records:
        r = getattr(rr, 'round_num', 0)
        n = getattr(rr, 'n_remaining', 0)
        f = getattr(rr, 'n_fixed_this', getattr(rr, 'fixed_count', 0))
        e = getattr(rr, 'best_energy', None)
        if e is None:
            e = 0.0
        rounds.append({'round': int(r), 'n_remaining': int(n), 'fixed_count': int(f), 'best_energy': float(e)})
    return rounds

# ========== 主实验 ==========
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
results = {'timestamp': timestamp, 'N': 1000, 'methods': {}}

print('=' * 60)
print('N=1000 全方法对比')
print('=' * 60)

N = 1000
J, h = generate_ising(N, density=0.05, seed=42)
print('问题: N=%d, 密度=0.05' % N)

# --- 1. Pure-SA（增量能量，充分退火）---
print('\n[1/4] Pure-SA（N*100步，充分退火）...')
sa_steps = N * 100  # 10万步
t0 = time.time()
s_sa = np.random.choice([-1, 1], size=N).astype(np.int8)
e_sa = energy(J, h, s_sa)
best_s = s_sa.copy()
best_e = e_sa
local_fields = h.copy() + J.dot(s_sa.astype(float))
trace_sa = []

for sweep in range(sa_steps):
    T = 2.0 * (0.001 / 2.0) ** (sweep / sa_steps)
    i = np.random.randint(N)
    old_si = s_sa[i]
    delta_e = -2.0 * old_si * local_fields[i]
    if delta_e < 0 or np.random.random() < np.exp(-delta_e / T):
        s_sa[i] = -old_si
        e_sa += delta_e
        local_fields += 2.0 * s_sa[i] * J[i, :]
        if e_sa < best_e:
            best_e = e_sa
            best_s = s_sa.copy()
    if sweep % max(1, sa_steps // 20) == 0:
        trace_sa.append((sweep, best_e))
        if sweep % max(1, sa_steps // 5) == 0:
            print('  sweep %d/%d: Best E=%.1f, T=%.4f' % (sweep, sa_steps, best_e, T))

t_sa = time.time() - t0
print('  Pure-SA: E=%.1f, 时间=%s' % (best_e, fmt_time(t_sa)))
results['methods']['pure_sa'] = {
    'energy': float(best_e), 'time': t_sa,
    'trace': [(int(s), float(e)) for s, e in trace_sa]
}

# --- 2. SA-v1 ---
print('\n[2/4] SA-v1（迭代消元）...')
try:
    from sa_iterative_v1 import solve_with_sa_v1
    t0 = time.time()
    s_v1, e_v1, res_v1 = solve_with_sa_v1(h, J, verbose=False)
    t_v1 = time.time() - t0
    n_rounds = len(res_v1.round_records)
    print('  SA-v1: E=%.1f, 时间=%s, 轮数=%d' % (e_v1, fmt_time(t_v1), n_rounds))
    results['methods']['sa_v1'] = {
        'energy': float(e_v1), 'time': t_v1, 'rounds': n_rounds,
        'rounds_info': extract_rounds(res_v1)
    }
except Exception as e:
    print('  SA-v1 失败: %s' % e)
    traceback.print_exc()
    results['methods']['sa_v1'] = {'error': str(e)}

# --- 3. SA-v4 ---
print('\n[3/4] SA-v4（迭代消元增强版）...')
try:
    from sa_iterative_v4 import solve_with_sa_v4
    t0 = time.time()
    s_v4, e_v4, res_v4 = solve_with_sa_v4(h, J, verbose=False)
    t_v4 = time.time() - t0
    n_rounds = len(res_v4.round_records)
    print('  SA-v4: E=%.1f, 时间=%s, 轮数=%d' % (e_v4, fmt_time(t_v4), n_rounds))
    results['methods']['sa_v4'] = {
        'energy': float(e_v4), 'time': t_v4, 'rounds': n_rounds,
        'rounds_info': extract_rounds(res_v4)
    }
except Exception as e:
    print('  SA-v4 失败: %s' % e)
    traceback.print_exc()
    results['methods']['sa_v4'] = {'error': str(e)}

# --- 4. SA-v5 ---
print('\n[4/4] SA-v5（固定数量+高置信度+哈密顿变换）...')
try:
    from sa_iterative_v5 import solve_with_sa_v5
    t0 = time.time()
    s_v5, e_v5, res_v5 = solve_with_sa_v5(h, J, verbose=True, max_iter=100, conf_thresh_init=0.95)
    t_v5 = time.time() - t0
    n_rounds = len(res_v5.round_records)
    print('  SA-v5: E=%.1f, 时间=%s, 轮数=%d' % (e_v5, fmt_time(t_v5), n_rounds))
    results['methods']['sa_v5'] = {
        'energy': float(e_v5), 'time': t_v5, 'rounds': n_rounds,
        'rounds_info': extract_rounds(res_v5)
    }
except Exception as e:
    print('  SA-v5 失败: %s' % e)
    traceback.print_exc()
    results['methods']['sa_v5'] = {'error': str(e)}

# --- 计算相对gap ---
energies = [results['methods'][m]['energy'] for m in results['methods'] if 'energy' in results['methods'][m]]
if energies:
    e_best = min(energies)
    for m in results['methods']:
        if 'energy' in results['methods'][m]:
            results['methods'][m]['gap_vs_best'] = (results['methods'][m]['energy'] - e_best) / max(abs(e_best), 1.0) * 100

print('\n' + '=' * 60)
print('结果汇总 (N=1000):')
print('-' * 60)
for m, label in [('pure_sa','Pure-SA'), ('sa_v1','SA-v1'), ('sa_v4','SA-v4'), ('sa_v5','SA-v5')]:
    if m in results['methods'] and 'energy' in results['methods'][m]:
        mi = results['methods'][m]
        print('  %-10s: E=%10.1f | gap=%6.2f%% | time=%10s | rounds=%s' % (
            label, mi['energy'], mi.get('gap_vs_best', 0), fmt_time(mi['time']), mi.get('rounds', '-')))
print('=' * 60)

# --- 保存JSON ---
out_path = r'D:\中间产物\compare_v5_%s.json' % timestamp
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('\nJSON: %s' % out_path)

# --- 画图 ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
colors = {'pure_sa': 'blue', 'sa_v1': 'green', 'sa_v4': 'red', 'sa_v5': 'purple'}
labels = {'pure_sa': 'Pure-SA', 'sa_v1': 'SA-v1', 'sa_v4': 'SA-v4', 'sa_v5': 'SA-v5'}

# 图1: 最终能量对比
ax = axes[0, 0]
methods = [m for m in ['pure_sa', 'sa_v1', 'sa_v4', 'sa_v5'] if m in results['methods'] and 'energy' in results['methods'][m]]
es = [results['methods'][m]['energy'] for m in methods]
ts = [results['methods'][m]['time'] for m in methods]
xs = range(len(methods))
ax.bar(xs, es, color=[colors[m] for m in methods])
ax.set_xticks(list(xs))
ax.set_xticklabels([labels[m] for m in methods], rotation=15)
ax.set_ylabel('Energy (lower=better)')
ax.set_title('N=1000: Final Energy')
for i, (m, e, t) in enumerate(zip(methods, es, ts)):
    ax.text(i, e, '%d\n(%s)' % (int(e), fmt_time(t)), ha='center', va='bottom')
ax.axhline(min(es), color='black', linestyle='--', alpha=0.5, label='Best')
ax.legend()

# 图2: SA-v1 和 SA-v4 收敛曲线
ax = axes[0, 1]
for m in ['sa_v1', 'sa_v4']:
    if m in results['methods'] and 'rounds_info' in results['methods'][m]:
        ri = results['methods'][m]['rounds_info']
        if ri:
            x = [r['round'] for r in ri]
            y = [r['best_energy'] for r in ri]
            ax.plot(x, y, 'o-', color=colors[m], label=labels[m], alpha=0.7)
ax.set_xlabel('Round')
ax.set_ylabel('Best Energy')
ax.set_title('SA-v1 & SA-v4 Convergence')
ax.grid(True)
ax.legend()

# 图3: SA-v5 收敛曲线
ax = axes[1, 0]
if 'sa_v5' in results['methods'] and 'rounds_info' in results['methods']['sa_v5']:
    ri = results['methods']['sa_v5']['rounds_info']
    if ri:
        x = [r['round'] for r in ri]
        y = [r['best_energy'] for r in ri]
        n = [r['n_remaining'] for r in ri]
        ax.plot(x, y, 'o-', color=colors['sa_v5'], label='Energy')
        ax2 = ax.twinx()
        ax2.plot(x, n, '--', color='orange', label='N remaining')
        ax.set_xlabel('Round')
        ax.set_ylabel('Best Energy', color=colors['sa_v5'])
        ax2.set_ylabel('N remaining', color='orange')
        ax.set_title('SA-v5 Convergence')
        ax.grid(True)
        ax.legend(loc='upper right')
        ax2.legend(loc='lower right')
else:
    ax.text(0.5, 0.5, 'No SA-v5 data', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('SA-v5 Convergence (no data)')

# 图4: 时间 vs 能量 (Pareto)
ax = axes[1, 1]
for m in methods:
    mi = results['methods'][m]
    ax.scatter(mi['time'], mi['energy'], s=200, c=colors[m], label=labels[m])
ax.set_xlabel('Time (s)')
ax.set_ylabel('Energy')
ax.set_title('Time vs Energy (Pareto Analysis)')
ax.grid(True)
ax.legend()

plt.tight_layout()
fig_path = out_path.replace('.json', '.png')
plt.savefig(fig_path, dpi=150)
plt.close()
print('PNG: %s' % fig_path)

print('\n实验完成!')
