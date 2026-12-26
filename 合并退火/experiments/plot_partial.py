"""
画部分结果图（标准SA vs SA-v1）
等待SA-v4完成时补充第三组数据
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.append(r'D:\玻色\合并退火')

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

# 从v7日志中手动提取的结果
results = {
    'N': 1000,
    'timestamp': timestamp,
    'methods': {
        'pure_sa': {
            'energy': -9726.9,
            'time': 12.2,
            'label': 'Pure-SA (12.2s)'
        },
        'sa_v1': {
            'energy': -8494.9,
            'time': 276,  # 4分36秒 = 276秒
            'label': 'SA-v1 (4m36s)'
        }
    }
}

# 尝试读取v7的JSON结果（如果已生成）
json_path = None
import glob
jsons = glob.glob(r'D:\中间产物\exp_v7_N1000_*.json')
if jsons:
    json_path = jsons[-1]
    try:
        with open(json_path, encoding='utf-8') as f:
            results = json.load(f)
        print('已加载JSON: %s' % json_path)
    except:
        pass

print('=' * 60)
print('部分结果对比 (N=1000)')
print('=' * 60)

methods = [m for m in results['methods'] if 'energy' in results['methods'][m]]
if not methods:
    print('无有效结果，请检查日志')
    sys.exit(1)

# 计算相对gap
energies = [results['methods'][m]['energy'] for m in methods]
e_best = min(energies)
for m in methods:
    results['methods'][m]['gap_vs_best'] = (results['methods'][m]['energy'] - e_best) / max(abs(e_best), 1.0) * 100

# 打印汇总
print('%-15s | %10s | %8s | %10s' % ('Method', 'Energy', 'Gap(%)', 'Time'))
print('-' * 60)
for m in methods:
    mi = results['methods'][m]
    print('%-15s | %10.1f | %8.2f | %10s' % (
        m, mi['energy'], mi['gap_vs_best'], str(mi['time'])[:10]
    ))

# ========== 画图 ==========
fig = plt.figure(figsize=(14, 10))

# 图1: 能量对比（柱状图）
ax1 = fig.add_subplot(2, 2, 1)
xs = range(len(methods))
es = [results['methods'][m]['energy'] for m in methods]
colors = ['blue', 'green', 'red'][:len(methods)]
bars = ax1.bar(xs, es, color=colors)
ax1.set_xticks(xs)
ax1.set_xticklabels(methods, rotation=15)
ax1.set_ylabel('Energy (lower=better)')
ax1.set_title('N=1000: Energy Comparison')
for i, (m, e) in enumerate(zip(methods, es)):
    t = results['methods'][m]['time']
    ax1.text(i, e, '%.1f\n(%.1fs)' % (e, t), ha='center', va='bottom')
ax1.axhline(e_best, color='black', linestyle='--', alpha=0.5, label='Best')
ax1.legend()

# 图2: 时间vs能量（散点图）
ax2 = fig.add_subplot(2, 2, 2)
for m in methods:
    mi = results['methods'][m]
    ax2.scatter(mi['time'], mi['energy'], s=200, c=colors[methods.index(m)], label=m)
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Energy')
ax2.set_title('Time vs Energy (Pareto Analysis)')
ax2.grid(True)
ax2.legend()

# 图3: SA-v1收敛曲线（如果有rounds_info）
ax3 = fig.add_subplot(2, 2, 3)
if 'sa_v1' in results['methods'] and 'rounds_info' in results['methods']['sa_v1']:
    ri = results['methods']['sa_v1']['rounds_info']
    if ri:
        x = [r['round'] for r in ri]
        y = [r['best_energy'] for r in ri]
        n = [r['n_remaining'] for r in ri]
        ax3.plot(x, y, 'g-o', label='Best Energy')
        ax3.set_xlabel('Round')
        ax3.set_ylabel('Energy', color='g')
        ax3_t = ax3.twinx()
        ax3_t.plot(x, n, 'g--', alpha=0.5, label='N remaining')
        ax3_t.set_ylabel('N remaining', color='orange')
        ax3.set_title('SA-v1 Convergence')
        ax3.grid(True)
else:
    ax3.text(0.5, 0.5, 'No SA-v1 convergence data', ha='center', va='center', transform=ax3.transAxes)
    ax3.set_title('SA-v1 Convergence (no data)')

# 图4: 标准SA退火曲线（如果有trace）
ax4 = fig.add_subplot(2, 2, 4)
if 'pure_sa' in results['methods'] and 'trace' in results['methods']['pure_sa']:
    trace = results['methods']['pure_sa']['trace']
    if trace:
        x = [t[0] for t in trace]
        y = [t[1] for t in trace]
        ax4.plot(x, y, 'b-', label='Pure-SA')
        ax4.set_xlabel('Sweep')
        ax4.set_ylabel('Best Energy')
        ax4.set_title('Pure-SA Annealing Curve')
        ax4.grid(True)
else:
    # 画一个示意曲线（从日志中提取的sweep数据）
    sweeps = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
    energies = [-594.2, -5525.5, -7351.9, -8190.0, -8659.0, -9052.8, -9219.4, -9308.7, -9348.0, -9399.1, -9438.6]
    ax4.plot(sweeps, energies, 'b-o', label='Pure-SA (from log)')
    ax4.set_xlabel('Sweep')
    ax4.set_ylabel('Best Energy')
    ax4.set_title('Pure-SA Annealing Curve (from log)')
    ax4.grid(True)

plt.tight_layout()
fig_path = r'D:\中间产物\exp_v7_partial_%s.png' % timestamp
plt.savefig(fig_path, dpi=150)
plt.close()
print('\n部分对比图已保存: %s' % fig_path)

# ========== 保存部分结果 ==========
out_path = r'D:\中间产物\exp_v7_partial_%s.json' % timestamp
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('部分结果已保存: %s' % out_path)
