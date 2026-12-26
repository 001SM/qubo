"""
大规模Ising问题对比 v2
- 小N（N=20）：暴力穷举求精确解，计算变量准确率
- 小N（N=30）：分支定界求精确解
- 大N（N=1000/10000）：仅SA方法对比
- 能量统一用 0.5*s^T*J*s + h^T*s（Ising标准定义，每对边算一次）
- 标准SA时间 = min(10x SA-v1时间, 120秒)
"""

import sys, time, json
import numpy as np
from itertools import product

sys.path.append('D:\\玻色\\合并退火')

from sa_iterative_v1 import solve_with_sa_v1
from sa_iterative_v4 import solve_with_sa_v4

OUTPUT_DIR = 'D:\\中间产物'

# ========== 统一能量函数 ==========
def ising_energy(s, J, h):
    """Ising标准能量：E = sum_{i<j} J[i,j]*s_i*s_j + sum_i h[i]*s_i"""
    s2 = s.astype(np.float64)
    quad = 0.5 * float(np.dot(s2.T, np.dot(J, s2)))
    lin = float(np.dot(h, s2))
    return quad + lin

# ========== 暴力穷举（N<=22） ==========
def brute_force(J, h, verbose=False):
    n = J.shape[0]
    assert n <= 22, "N>22 brute force infeasible"
    best_s = None
    best_e = float('inf')
    count = 0
    for bits in product([-1, 1], repeat=n):
        s = np.array(bits, dtype=np.int8)
        e = ising_energy(s, J, h)
        if e < best_e:
            best_e = e
            best_s = s.copy()
        count += 1
    if verbose:
        print("  [brute] %d combos, best=%.4f" % (count, best_e))
    return best_s, best_e

# ========== 分支定界改进版 ==========
def solve_bnb_improved(J, h, time_limit=120, verbose=False):
    n = J.shape[0]
    if n > 35:
        if verbose:
            print("  [BNB] N=%d too large, skip" % n)
        return None, None, 0, 0.0

    # 初始上界：贪心 + 局部搜索
    s = np.ones(n, dtype=np.int8)
    for i in range(n):
        s[i] = 1 if h[i] >= 0 else -1
    for _ in range(n * 3):
        improved = False
        for i in range(n):
            delta = 2 * s[i] * (h[i] + np.sum(J[i, :] * s) - J[i, i] * s[i])
            if delta < -1e-12:
                s[i] = -s[i]
                improved = True
        if not improved:
            break

    best_e = ising_energy(s, J, h)
    best_s = s.copy()
    if verbose:
        print("  [BNB] init upper bound: %.4f" % best_e)

    order = np.argsort(-np.abs(h))
    fixed = np.zeros(n, dtype=bool)
    partial = np.zeros(n, dtype=np.int8)
    nodes = [0]
    t0 = time.time()
    timed_out = [False]

    def lower_bound(fixed, partial):
        lb = 0.0
        for i in range(n):
            if fixed[i]:
                lb += h[i] * partial[i]
                for j in range(i + 1, n):
                    if fixed[j]:
                        lb += J[i, j] * partial[i] * partial[j]
        for i in range(n):
            if not fixed[i]:
                coeff = h[i]
                for j in range(n):
                    if j != i and fixed[j]:
                        coeff += J[i, j] * partial[j]
                lb += -abs(coeff)
        for i in range(n):
            if not fixed[i]:
                for j in range(i + 1, n):
                    if not fixed[j]:
                        lb += -abs(J[i, j])
        return lb

    def dfs(pos):
        if timed_out[0]:
            return
        nodes[0] += 1
        if nodes[0] % 50000 == 0:
            if time.time() - t0 > time_limit:
                timed_out[0] = True
                return
        if pos == n:
            e = ising_energy(partial, J, h)
            nonlocal best_e, best_s
            if e < best_e - 1e-12:
                best_e = e
                best_s = partial.copy()
            return
        idx = order[pos]
        for val in [1, -1]:
            partial[idx] = val
            fixed[idx] = True
            lb = lower_bound(fixed, partial)
            if lb < best_e - 1e-12:
                dfs(pos + 1)
            fixed[idx] = False

    dfs(0)
    elapsed = time.time() - t0
    if verbose:
        status = "timeout" if timed_out[0] else "done"
        print("  [BNB] %s: nodes=%d, best=%.4f, time=%.2fs" % (status, nodes[0], best_e, elapsed))
    return best_s, best_e, nodes[0], elapsed

# ========== 标准SA（时间限制） ==========
def solve_pure_sa_timed(J, h, max_time_sec=60, seed=None):
    if seed is not None:
        np.random.seed(seed)
    n = J.shape[0]
    s = np.ones(n, dtype=np.int8)
    for i in range(n):
        s[i] = 1 if np.random.random() < 0.5 else -1
    best_s = s.copy()
    best_e = ising_energy(s, J, h)
    t0 = time.time()
    sweep = 0
    T_start, T_end = 5.0, 0.001
    while True:
        elapsed = time.time() - t0
        if elapsed >= max_time_sec:
            break
        progress = min(1.0, elapsed / max_time_sec)
        T = T_start * ((T_end / T_start) ** progress)
        i = np.random.randint(n)
        delta = 2 * s[i] * (h[i] + np.sum(J[i, :] * s) - J[i, i] * s[i])
        if delta < 0 or np.random.random() < np.exp(-delta / max(T, 1e-12)):
            s[i] = -s[i]
            e = ising_energy(s, J, h)
            if e < best_e:
                best_e = e
                best_s = s.copy()
        sweep += 1
    return best_s, best_e, sweep

# ========== 生成Ising问题 ==========
def generate_ising(n, density=0.05, seed=42):
    np.random.seed(seed)
    J = np.zeros((n, n))
    n_edges = int(n * (n - 1) * density / 2)
    pairs = set()
    while len(pairs) < n_edges:
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        if i != j:
            key = (min(i, j), max(i, j))
            if key not in pairs:
                pairs.add(key)
    for (i, j) in pairs:
        val = (np.random.rand() - 0.5) * 2.0
        J[i, j] = val
        J[j, i] = val
    h = (np.random.rand(n) - 0.5) * 1.0
    return J, h

def variable_accuracy(s_test, s_ref):
    return float(np.mean(s_test == s_ref))

def fmt_time(t):
    if t < 1:
        return "%.0fms" % (t * 1000)
    if t < 60:
        return "%.1fs" % t
    return "%.1fmin" % (t / 60)

# ========== 主实验 ==========
configs = [
    {'n': 20,   'density': 0.3,  'seed': 42, 'exact': 'brute', 'label': 'small-exact'},
    {'n': 30,   'density': 0.3,  'seed': 42, 'exact': 'bnb',   'label': 'small-exact'},
    {'n': 1000,  'density': 0.05, 'seed': 42, 'exact': 'none',  'label': 'large-SA'},
    {'n': 10000, 'density': 0.05, 'seed': 42, 'exact': 'none',  'label': 'large-SA'},
]

all_results = []

for cfg in configs:
    n = cfg['n']
    density = cfg['density']
    seed = cfg['seed']
    exact_method = cfg['exact']
    label = cfg['label']

    print("")
    print("=" * 70)
    print("[%s] N = %d, density = %.2f, seed = %d" % (label, n, density, seed))
    print("=" * 70)

    J, h = generate_ising(n, density, seed)
    result = {'n': n, 'density': density, 'seed': seed, 'label': label}

    # 1. SA-v1
    print("")
    print("[1/4] SA-v1 (iterative, q=100)...")
    t0 = time.time()
    s_v1, e_v1_raw, res_v1 = solve_with_sa_v1(h, J, verbose=False)
    t_v1 = time.time() - t0
    rounds_v1 = 0
    if res_v1 is not None and hasattr(res_v1, 'round_records'):
        rounds_v1 = len(res_v1.round_records)
    e_v1 = ising_energy(2 * np.asarray(s_v1, dtype=np.int8) - 1, J, h)
    print("  SA-v1: energy=%.4f, time=%s, rounds=%d" % (e_v1, fmt_time(t_v1), rounds_v1))
    result['sa_v1'] = {'energy': e_v1, 'time': t_v1, 'rounds': rounds_v1}

    # 2. Pure SA (10x time, cap 120s)
    sa_timeout = min(120, max(10, t_v1 * 10))
    print("")
    print("[2/4] Pure SA (%s = min(10x v1, 120s))..." % fmt_time(sa_timeout))
    t0 = time.time()
    s_pure, e_pure, sweeps = solve_pure_sa_timed(J, h, max_time_sec=sa_timeout, seed=seed)
    t_pure = time.time() - t0
    print("  Pure SA: energy=%.4f, sweeps=%d, time=%s" % (e_pure, sweeps, fmt_time(t_pure)))
    result['pure_sa'] = {'energy': e_pure, 'time': t_pure, 'sweeps': sweeps}

    # 3. SA-v4
    print("")
    print("[3/4] SA-v4 (iterative enhanced)...")
    t0 = time.time()
    s_v4, e_v4_raw, res_v4 = solve_with_sa_v4(h, J, verbose=False)
    t_v4 = time.time() - t0
    rounds_v4 = 0
    if res_v4 is not None and hasattr(res_v4, 'round_records'):
        rounds_v4 = len(res_v4.round_records)
    e_v4 = ising_energy(2 * np.asarray(s_v4, dtype=np.int8) - 1, J, h)
    print("  SA-v4: energy=%.4f, time=%s, rounds=%d" % (e_v4, fmt_time(t_v4), rounds_v4))
    result['sa_v4'] = {'energy': e_v4, 'time': t_v4, 'rounds': rounds_v4}

    # 4. Exact
    s_exact = None
    e_exact = None
    has_exact = False

    if exact_method == 'brute':
        print("")
        print("[4/4] Brute force (2^%d = %d)..." % (n, 2**n))
        t0 = time.time()
        s_exact, e_exact = brute_force(J, h, verbose=True)
        t_exact = time.time() - t0
        has_exact = True
        print("  Exact: energy=%.4f, time=%s" % (e_exact, fmt_time(t_exact)))
        result['exact'] = {'method': 'brute', 'energy': e_exact, 'time': t_exact}
    elif exact_method == 'bnb':
        print("")
        print("[4/4] BNB (limit 120s)...")
        s_exact, e_exact, nodes, t_exact = solve_bnb_improved(J, h, time_limit=120, verbose=True)
        has_exact = (s_exact is not None and nodes > 1)
        if has_exact:
            print("  Exact: energy=%.4f, nodes=%d, time=%s" % (e_exact, nodes, fmt_time(t_exact)))
        else:
            print("  No exact solution found")
        result['exact'] = {'method': 'bnb', 'energy': e_exact, 'nodes': nodes, 'time': t_exact}
    else:
        print("")
        print("[4/4] Exact: N=%d too large, skip" % n)
        result['exact'] = {'method': 'none'}

    # Accuracy
    if has_exact and s_exact is not None:
        acc_pure = variable_accuracy(s_pure, s_exact)
        acc_v1   = variable_accuracy(2 * np.asarray(s_v1, dtype=np.int8) - 1, s_exact)
        acc_v4   = variable_accuracy(2 * np.asarray(s_v4, dtype=np.int8) - 1, s_exact)
        gap_pure = (e_pure - e_exact) / max(abs(e_exact), 1.0) * 100
        gap_v1   = (e_v1 - e_exact) / max(abs(e_exact), 1.0) * 100
        gap_v4   = (e_v4 - e_exact) / max(abs(e_exact), 1.0) * 100
        print("")
        print("  >>> Variable accuracy (exact energy=%.4f):" % e_exact)
        print("      Pure SA(10x):  acc=%.2f%%, gap=%+.2f%%, time=%s" % (acc_pure*100, gap_pure, fmt_time(t_pure)))
        print("      SA-v1:          acc=%.2f%%, gap=%+.2f%%, time=%s, rounds=%d" % (acc_v1*100, gap_v1, fmt_time(t_v1), rounds_v1))
        print("      SA-v4:          acc=%.2f%%, gap=%+.2f%%, time=%s, rounds=%d" % (acc_v4*100, gap_v4, fmt_time(t_v4), rounds_v4))
        result['accuracy'] = {
            'ref_energy': e_exact,
            'pure_sa': {'accuracy': acc_pure, 'gap_pct': gap_pure},
            'sa_v1':   {'accuracy': acc_v1,   'gap_pct': gap_v1},
            'sa_v4':   {'accuracy': acc_v4,   'gap_pct': gap_v4},
        }
    else:
        all_e = [e_pure, e_v1, e_v4]
        e_best = min(all_e)
        gap_pure = (e_pure - e_best) / max(abs(e_best), 1.0) * 100
        gap_v1   = (e_v1 - e_best) / max(abs(e_best), 1.0) * 100
        gap_v4   = (e_v4 - e_best) / max(abs(e_best), 1.0) * 100
        print("")
        print("  >>> No exact solution, best energy=%.4f (relative gap):" % e_best)
        print("      Pure SA(10x):  energy=%.4f, gap=%+.2f%%, time=%s" % (e_pure, gap_pure, fmt_time(t_pure)))
        print("      SA-v1:          energy=%.4f, gap=%+.2f%%, time=%s, rounds=%d" % (e_v1, gap_v1, fmt_time(t_v1), rounds_v1))
        print("      SA-v4:          energy=%.4f, gap=%+.2f%%, time=%s, rounds=%d" % (e_v4, gap_v4, fmt_time(t_v4), rounds_v4))
        result['no_exact_ref'] = {
            'best_energy': e_best,
            'pure_sa': {'gap_pct': gap_pure},
            'sa_v1':   {'gap_pct': gap_v1},
            'sa_v4':   {'gap_pct': gap_v4},
        }

    all_results.append(result)
    sys.stdout.flush()

# Save
import os
timestamp = time.strftime('%Y%m%d_%H%M%S')
out_path = os.path.join(OUTPUT_DIR, 'large_v2_' + timestamp + '.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print("")
print("Saved: " + out_path)

# Summary
print("")
print("=" * 90)
print("SUMMARY")
print("=" * 90)

for r in all_results:
    n = r['n']
    label = r['label']
    print("")
    print("--- N=%d (%s) ---" % (n, label))

    if 'accuracy' in r:
        e_ref = r['accuracy']['ref_energy']
        print("  Exact: energy=%.4f" % e_ref)
        print("  %-20s %14s %8s %10s %10s" % ("Method", "Energy", "gap(%)", "Var Acc", "Time"))
        print("  " + "-" * 80)
        pu = r['pure_sa']
        ap = r['accuracy']['pure_sa']
        print("  %-20s %+14.4f %+8.2f %9.2f%% %10s" % ("Pure SA(10x)", pu['energy'], ap['gap_pct'], ap['accuracy']*100, fmt_time(pu['time'])))
        v1 = r['sa_v1']
        a1 = r['accuracy']['sa_v1']
        print("  %-20s %+14.4f %+8.2f %9.2f%% %10s" % ("SA-v1", v1['energy'], a1['gap_pct'], a1['accuracy']*100, fmt_time(v1['time'])))
        v4 = r['sa_v4']
        a4 = r['accuracy']['sa_v4']
        print("  %-20s %+14.4f %+8.2f %9.2f%% %10s" % ("SA-v4", v4['energy'], a4['gap_pct'], a4['accuracy']*100, fmt_time(v4['time'])))
    else:
        e_best = r['no_exact_ref']['best_energy']
        print("  No exact, best energy=%.4f" % e_best)
        print("  %-20s %14s %8s %10s %6s" % ("Method", "Energy", "gap(%)", "Time", "Rounds"))
        print("  " + "-" * 80)
        pu = r['pure_sa']
        g1 = r['no_exact_ref']['pure_sa']['gap_pct']
        print("  %-20s %+14.4f %+8.2f %10s %6s" % ("Pure SA(10x)", pu['energy'], g1, fmt_time(pu['time']), "-"))
        v1 = r['sa_v1']
        g2 = r['no_exact_ref']['sa_v1']['gap_pct']
        print("  %-20s %+14.4f %+8.2f %10s %6d" % ("SA-v1", v1['energy'], g2, fmt_time(v1['time']), v1['rounds']))
        v4 = r['sa_v4']
        g4 = r['no_exact_ref']['sa_v4']['gap_pct']
        print("  %-20s %+14.4f %+8.2f %10s %6d" % ("SA-v4", v4['energy'], g4, fmt_time(v4['time']), v4['rounds']))

print("")
print("Done. Results: " + out_path)
