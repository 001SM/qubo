"""
N=100 分支定界求精确解（5小时限制）
后台运行，结果保存到JSON
"""
import sys
import os
import time
import json
from datetime import datetime

sys.path.append(r'D:\玻色\合并退火')
import numpy as np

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
    return np.sum(J * (np.outer(s, s))) / 2 + np.dot(h, s)

def solve_bnb_exact(J, h, time_limit=18000):
    n = len(h)
    best_energy = float('inf')
    best_s = None
    nodes = [0]
    timed_out = [False]
    start_time = time.time()
    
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
    order = np.argsort(-np.abs(h))
    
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
    
    print('[N=100] 分支定界搜索中（时间限制%s）...' % fmt_time(time_limit))
    dfs(0)
    elapsed = time.time() - start_time
    return best_s, best_energy, nodes[0], timed_out[0], elapsed

if __name__ == '__main__':
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print('=' * 60)
    print('N=100 分支定界（5小时限制）')
    print('=' * 60)
    
    N = 100
    np.random.seed(42)
    J, h = generate_ising(N, density=0.05, seed=42)
    
    s_ref, e_ref, nodes, timed_out, t_bnb = solve_bnb_exact(J, h, time_limit=18000)
    
    result = {
        'n': N,
        'exact_energy': float(e_ref) if e_ref != float('inf') else None,
        'exact_solution': s_ref.tolist() if s_ref is not None else None,
        'is_exact': not timed_out and s_ref is not None,
        'bnb_nodes': nodes,
        'bnb_time': t_bnb,
        'bnb_timed_out': timed_out,
        'timestamp': timestamp
    }
    
    if s_ref is not None and not timed_out:
        print('[OK] 精确解: E=%.4f, 节点数=%d, 时间=%s' % (e_ref, nodes, fmt_time(t_bnb)))
    else:
        print('[WARN] 未找到精确解（探索节点数=%d，超时=%s）' % (nodes, timed_out))
        # 贪心解
        s_ref = np.sign(-h - np.sum(J, axis=1))
        s_ref[s_ref == 0] = 1
        s_ref = s_ref.astype(np.int8)
        e_ref = energy(J, h, s_ref)
        result['greedy_energy'] = float(e_ref)
        result['greedy_solution'] = s_ref.tolist()
        print('  贪心解: E=%.4f' % e_ref)
    
    # 保存J, h用于后续对比
    np.save(r'D:\中间产物\exp_v5_N100_J.npy', J)
    np.save(r'D:\中间产物\exp_v5_N100_h.npy', h)
    if s_ref is not None:
        np.save(r'D:\中间产物\exp_v5_N100_ref_s.npy', s_ref)
    
    out_path = r'D:\中间产物\exp_v5_N100_%s.json' % timestamp
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print('结果已保存: %s' % out_path)
