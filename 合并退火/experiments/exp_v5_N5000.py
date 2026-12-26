"""
N=5000 各SA方法对比（Pure-SA, SA-v1, SA-v4）
插桩采集信息，输出JSON和对比图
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

def energy(J, h, s):
    return np.sum(J * (np.outer(s, s))) / 2 + np.dot(h, s)

# ========== 标准SA（插桩版）==========
def pure_sa_with_trace(J, h, max_sweeps=500000, temp_init=2.0, temp_final=0.001, verbose=False):
    n = len(h)
    s = np.random.choice([-1, 1], size=n)
    e = energy(J, h, s)
    best_s = s.copy()
    best_e = e
    trace = []
    
    for sweep in range(max_sweeps):
        t = temp_init * (temp_final / temp_init) ** (sweep / max_sweeps)
        accepted = 0
        for _ in range(n):
            i = np.random.randint(n)
            s_new = s.copy()
            s_new[i] = -s_new[i]
            e_new = energy(J, h, s_new)
            delta = e_new - e
            if delta < 0 or np.random.random() < np.exp(-delta / t):
                s = s_new
                e = e_new
                accepted += 1
                if e < best_e:
                    best_e = e
                    best_s = s.copy()
        if verbose and sweep % (max_sweeps // 10) == 0:
            print('  sweep %d/%d: E=%.4f, T=%.6f, accept=%.2f%%' % (sweep, max_sweeps, best_e, t, accepted/n*100))
        if sweep % max(1, max_sweeps // 200) == 0:
            trace.append((sweep, best_e, accepted / n))
    
    return best_s, best_e, trace

# ========== 主实验 ==========
def run_experiment():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results = {
        'timestamp': timestamp,
        'N': 5000,
        'methods': {}
    }
    
    print('=' * 60)
    print('N=5000 各SA方法对比')
    print('=' * 60)
    N = 5000
    np.random.seed(123)
    J = np.zeros((N, N))
    num_edges = int(N * (N - 1) / 2 * 0.05)
    pairs = [(i, j) for i in range(N) for j in range(i+1, N)]
    selected = np.random.choice(len(pairs), min(num_edges, len(pairs)), replace=False)
    for idx in selected:
        i, j = pairs[idx]
        J[i, j] = np.random.randn() * 2
    J = J + J.T
    h = np.random.randn(N) * 0.5
    
    # 保存J, h供后续分析
    np.save(r'D:\中间产物\exp_v5_N5000_J.npy', J)
    np.save(r'D:\中间产物\exp_v5_N5000_h.npy', h)
    
    # --- 1. 标准SA（跳过，N=5000太慢）---
    print('\n[1/3] 标准SA 跳过（N=5000计算量太大，预计需要数小时）')
    print('  如需运行，请单独启动或修改步数')
    
    # --- 2. SA-v1 ---
    print('\n[2/3] SA-v1（迭代消元）...')
    try:
        from sa_iterative_v1 import solve_with_sa_v1
        t0 = time.time()
        s_v1, e_v1, res_v1 = solve_with_sa_v1(h, J, verbose=False)
        t_v1 = time.time() - t0
        print('  SA-v1: E=%.4f, 时间=%s, 轮数=%d' % (e_v1, fmt_time(t_v1), len(res_v1.round_records)))
        
        rounds_info = []
        for rr in res_v1.round_records:
            rounds_info.append({
                'round': getattr(rr, 'round_num', getattr(rr, 'round', 0)),
                'n_remaining': getattr(rr, 'n_remaining', 0),
                'best_energy': getattr(rr, 'best_energy', None),
                'fixed_count': getattr(rr, 'n_fixed_this', getattr(rr, 'fixed_count', 0)),
            })
        
        results['methods']['sa_v1'] = {
            'energy': float(e_v1),
            'time': t_v1,
            'rounds': len(res_v1.round_records),
            'rounds_info': rounds_info
        }
    except Exception as e:
        print('  SA-v1 失败: %s' % e)
        import traceback
        traceback.print_exc()
        results['methods']['sa_v1'] = {'error': str(e)}
    
    # --- 3. SA-v4 ---
    print('\n[3/3] SA-v4（迭代消元增强版）...')
    try:
        from sa_iterative_v4 import solve_with_sa_v4
        t0 = time.time()
        s_v4, e_v4, res_v4 = solve_with_sa_v4(h, J, verbose=False)
        t_v4 = time.time() - t0
        print('  SA-v4: E=%.4f, 时间=%s, 轮数=%d' % (e_v4, fmt_time(t_v4), len(res_v4.round_records)))
        
        rounds_info = []
        for rr in res_v4.round_records:
            rounds_info.append({
                'round': getattr(rr, 'round_num', getattr(rr, 'round', 0)),
                'n_remaining': getattr(rr, 'n_remaining', 0),
                'best_energy': getattr(rr, 'best_energy', None),
                'fixed_count': getattr(rr, 'n_fixed_this', getattr(rr, 'fixed_count', 0)),
            })
        
        results['methods']['sa_v4'] = {
            'energy': float(e_v4),
            'time': t_v4,
            'rounds': len(res_v4.round_records),
            'rounds_info': rounds_info
        }
    except Exception as e:
        print('  SA-v4 失败: %s' % e)
        import traceback
        traceback.print_exc()
        results['methods']['sa_v4'] = {'error': str(e)}
    
    # --- 计算相对gap ---
    energies = []
    for method in results['methods']:
        if 'energy' in results['methods'][method]:
            energies.append(results['methods'][method]['energy'])
    
    if energies:
        e_best = min(energies)
        for method in results['methods']:
            if 'energy' in results['methods'][method]:
                e = results['methods'][method]['energy']
                gap = (e - e_best) / max(abs(e_best), 1.0) * 100
                results['methods'][method]['gap_vs_best'] = gap
        print('\n相对gap（越低越好）:')
        for method in results['methods']:
            if 'gap_vs_best' in results['methods'][method]:
                print('  %s: E=%.4f, gap=%.2f%%' % (method, results['methods'][method]['energy'], results['methods'][method]['gap_vs_best']))
    
    # --- 保存结果 ---
    out_path = os.path.join(r'D:\中间产物', 'exp_v5_N5000_%s.json' % timestamp)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print('\n结果已保存: %s' % out_path)
    
    # --- 画图 ---
    print('\n生成对比图...')
    fig_path = out_path.replace('.json', '.png')
    plot_results(results, fig_path)
    print('图已保存: %s' % fig_path)
    
    return results, out_path, fig_path

def plot_results(results, fig_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    methods = [m for m in results['methods'] if 'energy' in results['methods'][m]]
    energies = [results['methods'][m]['energy'] for m in methods]
    times = [results['methods'][m]['time'] for m in methods]
    
    # 图1: 最终能量对比
    ax = axes[0, 0]
    x = np.arange(len(methods))
    bars = ax.bar(x, energies, color=['blue', 'green', 'red'][:len(methods)])
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.set_ylabel('Energy (lower is better)')
    ax.set_title('N=5000: Final Energy Comparison')
    for i, (e, t) in enumerate(zip(energies, times)):
        ax.text(i, e, '%.1f\n(%.1fs)' % (e, t), ha='center', va='bottom')
    ax.axhline(min(energies), color='black', linestyle='--', alpha=0.5, label='Best')
    ax.legend()
    
    # 图2: SA-v1 收敛曲线
    ax = axes[0, 1]
    if 'sa_v1' in results['methods'] and 'rounds_info' in results['methods']['sa_v1']:
        rounds = results['methods']['sa_v1']['rounds_info']
        if rounds:
            x = [r['round'] for r in rounds]
            y = [r['best_energy'] for r in rounds]
            n_remain = [r['n_remaining'] for r in rounds]
            # 双y轴
            ax2 = ax.twinx()
            ax.plot(x, y, 'g-o', label='Best Energy')
            ax2.plot(x, n_remain, 'g--', alpha=0.5, label='N remaining')
            ax.set_xlabel('Round')
            ax.set_ylabel('Best Energy', color='g')
            ax2.set_ylabel('N remaining', color='orange')
            ax.set_title('SA-v1 Convergence')
            ax.grid(True)
    
    # 图3: SA-v4 收敛曲线
    ax = axes[1, 0]
    if 'sa_v4' in results['methods'] and 'rounds_info' in results['methods']['sa_v4']:
        rounds = results['methods']['sa_v4']['rounds_info']
        if rounds:
            x = [r['round'] for r in rounds]
            y = [r['best_energy'] for r in rounds]
            n_remain = [r['n_remaining'] for r in rounds]
            ax2 = ax.twinx()
            ax.plot(x, y, 'r-o', label='Best Energy')
            ax2.plot(x, n_remain, 'r--', alpha=0.5, label='N remaining')
            ax.set_xlabel('Round')
            ax.set_ylabel('Best Energy', color='r')
            ax2.set_ylabel('N remaining', color='orange')
            ax.set_title('SA-v4 Convergence')
            ax.grid(True)
    
    # 图4: 标准SA退火曲线
    ax = axes[1, 1]
    if 'pure_sa' in results['methods'] and 'trace' in results['methods']['pure_sa']:
        trace = results['methods']['pure_sa']['trace']
        if trace:
            x = [t[0] for t in trace]
            y = [t[1] for t in trace]
            ax.plot(x, y, 'b-', label='Pure-SA')
            ax.set_xlabel('Sweep')
            ax.set_ylabel('Best Energy')
            ax.set_title('Pure-SA Annealing Curve')
            ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()

if __name__ == '__main__':
    results, out_path, fig_path = run_experiment()
    print('\nN=5000 实验完成！')
    print('结果文件: %s' % out_path)
    print('对比图: %s' % fig_path)
