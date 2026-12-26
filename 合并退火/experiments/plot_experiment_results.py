"""
Ising 对比实验结果绘图
输出: D:\中间产物\ising_benchmark_report.png (综合对比图)
"""

import sys, os, pickle, numpy as np
sys.path.insert(0, r'D:\玻色\合并退火')
from experiment_large_ising import *

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = r'D:\中间产物'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════
# 1. 加载数据
# ═══════════════════════════════════════════════════════

results = {}
for n in [500, 1000]:
    path = os.path.join(OUTPUT_DIR, f'ising_exp_{n}vars.pkl')
    with open(path, 'rb') as f:
        results[n] = pickle.load(f)


# ═══════════════════════════════════════════════════════
# 2. MIPLIB 参考数据
# ═══════════════════════════════════════════════════════

miplib_ref = {
    "instance": "hgms-det",
    "n_vars": 1322,
    "n_binary": 547,
    "n_continuous": 775,
    "n_constraints": 9752,
    "objective": -47314.08587415493,
    "status": "hard (solved)",
    "solver": "Gurobi/CPLEX (MIP)",
    "note": "MIP问题，非纯QUBO，仅供参考规模对比",
}


# ═══════════════════════════════════════════════════════
# 3. 创建综合图表
# ═══════════════════════════════════════════════════════

fig = plt.figure(figsize=(20, 14))
fig.suptitle('QAOA-Iterative Elimination vs Classical vs D-Wave\n'
             'Large-Scale Ising Model Benchmark',
             fontsize=16, fontweight='bold', y=0.98)

# ── 子图1: 能量收敛曲线（QAOA vs SA）──────────────────
ax1 = fig.add_subplot(2, 3, 1)
for n, res in results.items():
    rounds = np.arange(1, len(res.round_records) + 1)
    energies = [r.energy_so_far for r in res.round_records]
    ax1.plot(rounds, energies, 'o-', linewidth=2, markersize=6, label=f'QAOA N={n}')
    # SA 参考线
    ax1.axhline(y=res.sa_result.best_energy, color='red' if n == 500 else 'orange',
                linestyle='--', alpha=0.6, label=f'SA N={n}')
ax1.set_xlabel('Round', fontsize=11)
ax1.set_ylabel('Energy', fontsize=11)
ax1.set_title('Energy Convergence: QAOA vs SA', fontsize=12, fontweight='bold')
ax1.legend(fontsize=9, loc='lower left')
ax1.grid(True, alpha=0.3)

# ── 子图2: 不稳定比例 + 置信度变化 ──────────────────
ax2 = fig.add_subplot(2, 3, 2)
colors = {500: '#2196F3', 1000: '#FF9800'}
for n, res in results.items():
    rounds = np.arange(1, len(res.round_records) + 1)
    unstable = [r.unstable_ratio * 100 for r in res.round_records]
    confs = [r.median_conf * 100 for r in res.round_records]
    ax2.plot(rounds, unstable, 's-', linewidth=2, markersize=6,
             color=colors[n], label=f'Unstable% N={n}')
    ax2.plot(rounds, confs, '^--', linewidth=1.5, markersize=5,
             color=colors[n], alpha=0.5, label=f'MedConf% N={n}')
ax2.axhline(y=92, color='gray', linestyle=':', alpha=0.5, label='Threshold 92%')
ax2.set_xlabel('Round', fontsize=11)
ax2.set_ylabel('Percentage (%)', fontsize=11)
ax2.set_title('Unstable Ratio & Confidence Trend', fontsize=12, fontweight='bold')
ax2.legend(fontsize=8, loc='best')
ax2.grid(True, alpha=0.3)

# ── 子图3: 三方法时间对比 ──────────────────────────
ax3 = fig.add_subplot(2, 3, 3)
methods = ['QAOA\n(Simulator)', 'SA\n(Classical)', 'D-Wave\n(Estimated)']
n_list = [500, 1000]
x = np.arange(len(methods))
width = 0.35

for i, n in enumerate(n_list):
    res = results[n]
    times = [res.qaoa_time, res.sa_result.time_total, res.dwave_estimate.total_time_s]
    bars = ax3.bar(x + i * width, times, width, alpha=0.8,
                   label=f'N={n}', color=colors[n])
    for bar, t in zip(bars, times):
        if t > 60:
            label = f'{t/60:.1f}m'
        else:
            label = f'{t:.1f}s'
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times)*0.02,
                 label, ha='center', va='bottom', fontsize=8)

ax3.set_ylabel('Time (seconds)', fontsize=11)
ax3.set_title('Runtime Comparison (log scale)', fontsize=12, fontweight='bold')
ax3.set_xticks(x + width / 2)
ax3.set_xticklabels(methods, fontsize=9)
ax3.set_yscale('log')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3, axis='y')

# ── 子图4: 能量对比柱状图 ──────────────────────────
ax4 = fig.add_subplot(2, 3, 4)
x2 = np.arange(len(n_list))
width2 = 0.3

qaoa_energies = [results[n].qaoa_energy for n in n_list]
sa_energies = [results[n].sa_result.best_energy for n in n_list]

bars1 = ax4.bar(x2 - width2/2, qaoa_energies, width2, color='#4CAF50', alpha=0.8, label='QAOA')
bars2 = ax4.bar(x2 + width2/2, sa_energies, width2, color='#F44336', alpha=0.8, label='SA')

for bar, e in zip(bars1, qaoa_energies):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() - abs(e)*0.1,
             f'{e:.1f}', ha='center', va='top', fontsize=8, color='white')
for bar, e in zip(bars2, sa_energies):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() - abs(e)*0.1,
             f'{e:.1f}', ha='center', va='top', fontsize=8, color='white')

# 标注胜负
for i, n in enumerate(n_list):
    gap = (results[n].qaoa_energy - results[n].sa_result.best_energy) / abs(results[n].sa_result.best_energy) * 100
    winner = 'QAOA WIN' if gap < 0 else 'SA WIN'
    ax4.text(i, max(qaoa_energies[i], sa_energies[i]) * 0.85,
             f'{gap:+.1f}%\n{winner}', ha='center', fontsize=9, fontweight='bold',
             color='green' if gap < 0 else 'red')

ax4.set_xticks(x2)
ax4.set_xticklabels([f'N={n}' for n in n_list], fontsize=11)
ax4.set_ylabel('Energy (lower is better)', fontsize=11)
ax4.set_title('Solution Quality: QAOA vs SA', fontsize=12, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')

# ── 子图5: 每轮固定变量数 + SA能量历史 ──────────────────
ax5 = fig.add_subplot(2, 3, 5)
for n, res in results.items():
    rounds = np.arange(1, len(res.round_records) + 1)
    fixed = [r.n_fixed for r in res.round_records]
    ax5.bar(rounds + (0 if n == 500 else -0.2), fixed, width=0.4,
            color=colors[n], alpha=0.7, label=f'Fixed/round N={n}')
ax5.set_xlabel('Round', fontsize=11)
ax5.set_ylabel('Variables Fixed', fontsize=11)
ax5.set_title('Fix Rate per Round', fontsize=12, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3, axis='y')

# ── 子图6: 综合数据表 + MIPLIB参考 ──────────────────
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('tight')
ax6.axis('off')

# 构建表格数据
table_data = [
    ['Metric', 'N=500', 'N=1000', 'MIPLIB hgms-det'],
    ['Variables', '500', '1000', '1322 (547 bin)'],
    ['Edges', '3,742', '14,985', '9,752 constraints'],
    ['QAOA Energy', f'{results[500].qaoa_energy:.2f}', f'{results[1000].qaoa_energy:.2f}', 'N/A (MIP)'],
    ['SA Energy', f'{results[500].sa_result.best_energy:.2f}', f'{results[1000].sa_result.best_energy:.2f}', 'N/A'],
    ['QAOA Time', f'{results[500].qaoa_time:.0f}s', f'{results[1000].qaoa_time:.0f}s', 'N/A'],
    ['SA Time', f'{results[500].sa_result.time_total:.0f}s', f'{results[1000].sa_result.time_total:.0f}s', 'N/A'],
    ['DWave Est.', f'{results[500].dwave_estimate.total_time_s:.0f}s', f'{results[1000].dwave_estimate.total_time_s:.0f}s', 'N/A'],
    ['QAOA Rounds', f'{results[500].qaoa_rounds}', f'{results[1000].qaoa_rounds}', 'N/A'],
    ['Match Rate', f'{np.mean(results[500].qaoa_bits==results[500].sa_result.best_bits)*100:.1f}%',
                  f'{np.mean(results[1000].qaoa_bits==results[1000].sa_result.best_bits)*100:.1f}%', 'N/A'],
    ['Energy Gap', f'{(results[500].qaoa_energy-results[500].sa_result.best_energy)/abs(results[500].sa_result.best_energy)*100:+.1f}%',
                   f'{(results[1000].qaoa_energy-results[1000].sa_result.best_energy)/abs(results[1000].sa_result.best_energy)*100:+.1f}%', 'N/A'],
    ['MIPLIB Obj.', '', '', f'{miplib_ref["objective"]:.2f}'],
]

table = ax6.table(cellText=table_data, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1.0, 1.3)

# 表头样式
for i in range(4):
    table[0, i].set_facecolor('#1976D2')
    table[0, i].set_text_props(color='white', fontweight='bold')

# 胜负行高亮
for j in [8, 9, 10]:
    for i in range(1, 4):
        table[j, i].set_facecolor('#E3F2FD')

ax6.set_title('Results Summary & MIPLIB Reference', fontsize=12, fontweight='bold', y=1.02)

# ── D-Wave 估算说明 ──────────────────────────────────
dw_note = (
    "D-Wave Advantage 6.3 Parameters:\n"
    "  - ~5600 physical qubits (Pegasus topology)\n"
    "  - Annealing: 20us/sample, Readout: 120us\n"
    "  - 1000 samples/subproblem, ~10ms embedding\n"
    "  - Time = subproblems * (embed + samples*anneal)\n"
    f"  - N=500: {results[500].dwave_estimate.total_subproblems:,} subproblems\n"
    f"  - N=1000: {results[1000].dwave_estimate.total_subproblems:,} subproblems"
)
fig.text(0.02, 0.01, dw_note, fontsize=7, fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout(rect=[0, 0.08, 1, 0.95])

# ── 保存 ────────────────────────────────────────────
png_path = os.path.join(OUTPUT_DIR, 'ising_benchmark_report.png')
fig.savefig(png_path, dpi=150, bbox_inches='tight')
print(f'Comprehensive report saved: {png_path}')
plt.close()

# ═══════════════════════════════════════════════════════
# 4. 单独图表: SA 收敛曲线
# ═══════════════════════════════════════════════════════

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

for idx, (n, res) in enumerate(results.items()):
    ax = axes2[idx]
    sa_history = res.sa_result.energy_history
    steps = np.arange(0, len(sa_history)) * 1000  # 每1000步记录一次
    ax.plot(steps, sa_history, '-', linewidth=1, color='#E91E63', alpha=0.8)
    ax.axhline(y=res.qaoa_energy, color='#4CAF50', linestyle='--',
               linewidth=2, label=f'QAOA final: {res.qaoa_energy:.1f}')
    ax.set_xlabel('SA Steps', fontsize=11)
    ax.set_ylabel('Energy', fontsize=11)
    ax.set_title(f'SA Convergence N={n}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

fig2.suptitle('Simulated Annealing Convergence Curves', fontsize=14, fontweight='bold')
fig2.tight_layout()
sa_path = os.path.join(OUTPUT_DIR, 'ising_sa_convergence.png')
fig2.savefig(sa_path, dpi=150, bbox_inches='tight')
print(f'SA convergence saved: {sa_path}')
plt.close()

# ═══════════════════════════════════════════════════════
# 5. 大图: 时间对比柱状图 (独立)
# ═══════════════════════════════════════════════════════

fig3, ax_time = plt.subplots(figsize=(10, 6))

categories = ['N=500', 'N=1000']
qaao_times = [results[500].qaoa_time, results[1000].qaoa_time]
sa_times = [results[500].sa_result.time_total, results[1000].sa_result.time_total]
dw_times = [results[500].dwave_estimate.total_time_s, results[1000].dwave_estimate.total_time_s]

x_pos = np.arange(len(categories))
width = 0.25

b1 = ax_time.bar(x_pos - width, qaao_times, width, color='#2196F3', alpha=0.85, label='QAOA (Simulator)')
b2 = ax_time.bar(x_pos, sa_times, width, color='#4CAF50', alpha=0.85, label='SA (Classical)')
b3 = ax_time.bar(x_pos + width, dw_times, width, color='#FF9800', alpha=0.85, label='D-Wave (Estimated)')

for bars, name in [(b1, 'QAOA'), (b2, 'SA'), (b3, 'D-Wave')]:
    for bar in bars:
        h = bar.get_height()
        if h > 3600:
            label = f'{h/3600:.1f}h'
        elif h > 60:
            label = f'{h/60:.1f}m'
        else:
            label = f'{h:.0f}s'
        ax_time.text(bar.get_x() + bar.get_width()/2, h + max(qaao_times)*0.01,
                     label, ha='center', fontsize=9, fontweight='bold')

# 速度倍数标注
for i, n in enumerate([500, 1000]):
    speedup = dw_times[i] / qaao_times[i]
    ax_time.annotate(f'Simulator {speedup:.1f}x\nfaster than D-Wave',
                     xy=(i + width, qaao_times[i]),
                     xytext=(i + width, qaao_times[i] * 0.4),
                     fontsize=8, ha='center',
                     arrowprops=dict(arrowstyle='->', color='gray'),
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

ax_time.set_xticks(x_pos)
ax_time.set_xticklabels(categories, fontsize=12)
ax_time.set_ylabel('Time (seconds, log scale)', fontsize=12)
ax_time.set_title('Runtime Comparison: QAOA Simulator vs SA vs D-Wave', fontsize=14, fontweight='bold')
ax_time.set_yscale('log')
ax_time.legend(fontsize=11, loc='upper left')
ax_time.grid(True, alpha=0.3, axis='y')

fig3.tight_layout()
time_path = os.path.join(OUTPUT_DIR, 'ising_time_comparison.png')
fig3.savefig(time_path, dpi=150, bbox_inches='tight')
print(f'Time comparison saved: {time_path}')
plt.close()

print('\nAll charts generated successfully!')
print(f'Output directory: {OUTPUT_DIR}')
for f in ['ising_benchmark_report.png', 'ising_sa_convergence.png', 'ising_time_comparison.png']:
    full = os.path.join(OUTPUT_DIR, f)
    if os.path.exists(full):
        size_mb = os.path.getsize(full) / 1024 / 1024
        print(f'  {f} ({size_mb:.1f} MB)')
