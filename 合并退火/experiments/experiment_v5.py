"""
大规模Ising模型对比实验 v5
- N=100: 分支定界求精确解（5小时限制），作为基准
- N=5000: 各SA方法对比（Pure-SA, SA-v1, SA-v4）
- 插桩采集：时间、能量、gap、变量准确率、每轮收敛曲线
- 输出：JSON日志 + 对比图
"""

import sys
import os
import time
import json
import itertools
from datetime import datetime

sys.path.append(r'D:\玻色\合并退火')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ========== 工具函数 ==========

def fmt_time(seconds):
    if seconds < 60:
        return '%.1fs' % seconds
    elif seconds < 3600:
        return '%d分%d秒' % (seconds // 60, seconds % 60)
    else:
        return '%.1f小时' % (seconds / 3600)

def generate_ising(n, density=0.05, seed=None):
    if seed is not None:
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
    """统一能量函数：E = sum_ij J_ij s_i s_j + sum_i h_i s_i"""
    return np.sum(J * (np.outer(s, s))) / 2 + np.dot(h, s)

def variable_accuracy(s1, s2):
    if s1 is None or s2 is None:
        return 0.0
    return np.mean(s1 == s2)

# ========== 分支定界（精确求解，带时间限制）==========

def solve_bnb_exact(J, h, time_limit=18000):
    """
    分支定界求精确解，带时间限制
    返回：(best_s, best_energy, nodes_explored, timed_out)
    """
    n = len(h)
    best_energy = float('inf')
    best_s = None
    nodes = [0]
    timed_out = [False]
    start_time = time.time()
    
    # 下界估计（宽松）
    def lower_bound(fixed_mask, fixed_vals):
        # 有效下界：固定部分精确 + 每个未固定变量 -|局部场| + 未固定-未固定耦合 -|J_ij|
        # （修复：旧版把未固定变量按 +1 计入完整能量当基值，系统性高估，不合法）
        unfixed = ~fixed_mask
        fixed = fixed_mask
        if not unfixed.any():
            return energy(J, h, fixed_vals)
        lb = 0.0
        if fixed.any():
            sF = fixed_vals[fixed].astype(np.float64)
            lb += float(h[fixed] @ sF)
            lb += float(0.5 * sF @ J[np.ix_(fixed, fixed)] @ sF)
            field = h[unfixed].astype(np.float64) + J[np.ix_(unfixed, fixed)] @ sF
        else:
            field = h[unfixed].astype(np.float64)
        lb += -float(np.abs(field).sum())
        lb += -0.5 * float(np.abs(J[np.ix_(unfixed, unfixed)]).sum())
        return lb
    
    fixed_mask = np.zeros(n, dtype=bool)
    fixed_vals = np.ones(n, dtype=np.int8)
    order = np.argsort(-np.abs(h))  # 先固定|h|大的
    
    def dfs(pos):
        nodes[0] += 1
        if time.time() - start_time > time_limit:
            timed_out[0] = True
            return
        if pos == n:
            e = energy(J, h, fixed_vals)
            nonlocal best_energy, best_s
            if e < best_energy - 1e-12:
                best_energy = e
                best_s = fixed_vals.copy()
            return
        idx = order[pos]
        for val in [1, -1]:
            fixed_vals[idx] = val
            fixed_mask[idx] = True
            lb = lower_bound(fixed_mask, fixed_vals)
            if lb < best_energy - 1e-12:
                dfs(pos + 1)
            fixed_mask[idx] = False
            if timed_out[0]:
                return
    
    print('  分支定界搜索中...')
    dfs(0)
    elapsed = time.time() - start_time
    return best_s, best_energy, nodes[0], timed_out[0]

# ========== 标准SA（Pure-SA，插桩版）==========

def pure_sa_with_trace(J, h, max_sweeps=1000000, temp_init=2.0, temp_final=0.001, verbose=False):
    """
    标准SA，插桩采集每轮能量
    返回：(s, energy, trace)
    trace = [(sweep, energy, accept_rate), ...]
    """
    n = len(h)
    s = np.random.choice([-1, 1], size=n)
    e = energy(J, h, s)
    trace = []
    
    for sweep in range(max_sweeps):
        t = temp_init * (temp_final / temp_init) ** (sweep / max_sweeps)
        # 单轮：n次随机翻转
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
        if verbose and sweep % (max_sweeps // 10) == 0:
            print('  sweep %d: E=%.4f, T=%.6f' % (sweep, e, t))
        if sweep % (max_sweeps // 100) == 0:
            trace.append((sweep, e, accepted / n))
    
    return s, e, trace

# ========== 主实验 ==========

def run_experiment():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results = {
        'timestamp': timestamp,
        'configs': [],
        'results': {}
    }
    
    # ========== 实验1: N=100，求精确解 ==========
    print('=' * 60)
    print('实验1: N=100，分支定界求精确解（5小时限制）')
    print('=' * 60)
    N1 = 100
    J1, h1 = generate_ising(N1, density=0.05, seed=42)
    
    t0 = time.time()
    s_ref, e_ref, nodes, timed_out = solve_bnb_exact(J1, h1, time_limit=18000)
    t_bnb = time.time() - t0
    
    if s_ref is not None and not timed_out:
        print('[OK] 精确解: E=%.4f, 节点数=%d, 时间=%s' % (e_ref, nodes, fmt_time(t_bnb)))
        has_exact = True
    else:
        print('[WARN] 未找到精确解（探索节点数=%d，超时=%s），用贪心解作为参考' % (nodes, timed_out))
        # 贪心解
        s_ref = np.sign(-h1 - np.sum(J1, axis=1))
        s_ref[s_ref == 0] = 1
        s_ref = s_ref.astype(np.int8)
        e_ref = energy(J1, h1, s_ref)
        has_exact = False
    
    results['N100'] = {
        'n': N1,
        'exact_solution': s_ref.tolist() if s_ref is not None else None,
        'exact_energy': float(e_ref),
        'is_exact': has_exact,
        'bnb_nodes': nodes,
        'bnb_time': t_bnb,
        'bnb_timed_out': timed_out
    }
    
    # ========== 实验2: N=5000，各SA方法对比 ==========
    print('\n' + '=' * 60)
    print('实验2: N=5000，各SA方法对比')
    print('=' * 60)
    N2 = 5000
    J2, h2 = generate_ising(N2, density=0.05, seed=123)
    
    # --- 2.1 标准SA（长时间退火）---
    print('\n[1/4] 标准SA（长时间退火）...')
    t0 = time.time()
    # 先跑一小段，估计标准SA的时间
    _, _, trace_test = pure_sa_with_trace(J2, h2, max_sweeps=1000, verbose=False)
    t_1000 = time.time() - t0
    # 标准SA跑 10 * t_v1_estimated 的时间
    # 先跑v1估计时间
    print('  估计标准SA时间...')
    
    sa_sweeps = min(500000, N2 * 100)  # 上限50万步
    t0 = time.time()
    s_sa, e_sa, trace_sa = pure_sa_with_trace(J2, h2, max_sweeps=sa_sweeps, verbose=False)
    t_sa = time.time() - t0
    print('  标准SA: E=%.4f, 时间=%s' % (e_sa, fmt_time(t_sa)))
    
    results['N5000'] = {
        'n': N2,
        'pure_sa': {
            'energy': float(e_sa),
            'time': t_sa,
            'trace': [(int(s), float(e), float(a)) for s, e, a in trace_sa]
        }
    }
    
    # --- 2.2 SA-v1（迭代消元）---
    print('\n[2/4] SA-v1（迭代消元）...')
    try:
        from sa_iterative_v1 import solve_with_sa_v1
        t0 = time.time()
        s_v1, e_v1, res_v1 = solve_with_sa_v1(h2, J2, verbose=False)
        t_v1 = time.time() - t0
        print('  SA-v1: E=%.4f, 时间=%s, 轮数=%d' % (e_v1, fmt_time(t_v1), len(res_v1.round_records)))
        
        # 采集每轮信息
        rounds_info = []
        for rr in res_v1.round_records:
            rounds_info.append({
                'round': getattr(rr, 'round_num', getattr(rr, 'round', 0)),
                'n_remaining': getattr(rr, 'n_remaining', 0),
                'best_energy': getattr(rr, 'best_energy', None),
                'fixed_count': getattr(rr, 'n_fixed_this', getattr(rr, 'fixed_count', 0)),
            })
        
        results['N5000']['sa_v1'] = {
            'energy': float(e_v1),
            'time': t_v1,
            'rounds': len(res_v1.round_records),
            'rounds_info': rounds_info
        }
    except Exception as e:
        print('  SA-v1 失败: %s' % e)
        results['N5000']['sa_v1'] = {'error': str(e)}
    
    # --- 2.3 SA-v4（迭代消元增强版）---
    print('\n[3/4] SA-v4（迭代消元增强版）...')
    try:
        from sa_iterative_v4 import solve_with_sa_v4
        t0 = time.time()
        s_v4, e_v4, res_v4 = solve_with_sa_v4(h2, J2, verbose=False)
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
        
        results['N5000']['sa_v4'] = {
            'energy': float(e_v4),
            'time': t_v4,
            'rounds': len(res_v4.round_records),
            'rounds_info': rounds_info
        }
    except Exception as e:
        print('  SA-v4 失败: %s' % e)
        results['N5000']['sa_v4'] = {'error': str(e)}
    
    # --- 2.4 计算gap（相对于N=5000各方法的最优能量）---
    print('\n[4/4] 计算gap...')
    energies = []
    for method in ['pure_sa', 'sa_v1', 'sa_v4']:
        if method in results['N5000'] and 'energy' in results['N5000'][method]:
            energies.append(results['N5000'][method]['energy'])
    
    if energies:
        e_best = min(energies)
        for method in ['pure_sa', 'sa_v1', 'sa_v4']:
            if method in results['N5000'] and 'energy' in results['N5000'][method]:
                e = results['N5000'][method]['energy']
                gap = (e - e_best) / max(abs(e_best), 1.0) * 100
                results['N5000'][method]['gap_vs_best'] = gap
                print('  %s: E=%.4f, gap=%.2f%%' % (method, e, gap))
    
    # ========== 保存结果 ==========
    out_path = os.path.join(r'D:\中间产物', 'exp_v5_%s.json' % timestamp)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print('\n结果已保存: %s' % out_path)
    
    # ========== 画图 ==========
    print('\n生成对比图...')
    plot_results(results, out_path.replace('.json', '.png'))
    
    return results, out_path

def plot_results(results, fig_path):
    """画对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 图1: N=5000 各方法最终能量对比
    ax = axes[0, 0]
    if 'N5000' in results:
        methods = []
        energies = []
        times = []
        for method in ['pure_sa', 'sa_v1', 'sa_v4']:
            if method in results['N5000'] and 'energy' in results['N5000'][method]:
                methods.append(method)
                energies.append(results['N5000'][method]['energy'])
                times.append(results['N5000'][method]['time'])
        
        x = np.arange(len(methods))
        bars = ax.bar(x, energies, color=['blue', 'green', 'red'])
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15)
        ax.set_ylabel('Energy (lower is better)')
        ax.set_title('N=5000: Final Energy Comparison')
        for i, (e, t) in enumerate(zip(energies, times)):
            ax.text(i, e, '%.1f\n(%.1fs)' % (e, t), ha='center', va='bottom')
    
    # 图2: SA-v1 每轮能量收敛曲线
    ax = axes[0, 1]
    if 'N5000' in results and 'sa_v1' in results['N5000'] and 'rounds_info' in results['N5000']['sa_v1']:
        rounds = results['N5000']['sa_v1']['rounds_info']
        if rounds:
            x = [r['round'] for r in rounds]
            y = [r['best_energy'] for r in rounds]
            ax.plot(x, y, 'g-o', label='SA-v1')
            ax.set_xlabel('Round')
            ax.set_ylabel('Best Energy')
            ax.set_title('SA-v1 Convergence')
            ax.grid(True)
    
    # 图3: SA-v4 每轮能量收敛曲线
    ax = axes[1, 0]
    if 'N5000' in results and 'sa_v4' in results['N5000'] and 'rounds_info' in results['N5000']['sa_v4']:
        rounds = results['N5000']['sa_v4']['rounds_info']
        if rounds:
            x = [r['round'] for r in rounds]
            y = [r['best_energy'] for r in rounds]
            ax.plot(x, y, 'r-o', label='SA-v4')
            ax.set_xlabel('Round')
            ax.set_ylabel('Best Energy')
            ax.set_title('SA-v4 Convergence')
            ax.grid(True)
    
    # 图4: 标准SA退火曲线（如果有trace）
    ax = axes[1, 1]
    if 'N5000' in results and 'pure_sa' in results['N5000'] and 'trace' in results['N5000']['pure_sa']:
        trace = results['N5000']['pure_sa']['trace']
        if trace:
            x = [t[0] for t in trace]
            y = [t[1] for t in trace]
            ax.plot(x, y, 'b-', label='Pure-SA')
            ax.set_xlabel('Sweep')
            ax.set_ylabel('Energy')
            ax.set_title('Pure-SA Annealing Curve')
            ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    print('图已保存: %s' % fig_path)

if __name__ == '__main__':
    results, out_path = run_experiment()
    print('\n实验完成！')
    print('结果文件: %s' % out_path)
    print('对比图: %s.png' % out_path[:-5])
