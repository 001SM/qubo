"""
大规模Ising问题对比：标准SA（10x时间）vs SA-v1 vs SA-v4 vs 分支定界（小N only）
Python 3.10 兼容（不用f-string嵌套引号）
"""

import sys, time, json
import numpy as np

sys.path.append('D:\\玻色\\合并退火')

from sa_iterative_v1 import solve_with_sa_v1
from sa_iterative_v4 import solve_with_sa_v4
from branch_and_bound import solve_bnb_iterative

OUTPUT_DIR = 'D:\\中间产物'

# ========== 时间限制的标准SA ==========
def solve_pure_sa_timed(J, h, max_time_sec=60, seed=None, T_start=5.0, T_end=0.001):
    if seed is not None:
        np.random.seed(seed)
    n = J.shape[0]
    s = np.ones(n, dtype=np.int8)
    for i in range(n):
        s[i] = 1 if np.random.random() < 0.5 else -1

    def energy(s):
        s2 = s.astype(np.float64)
        return float(np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))

    best_s = s.copy()
    best_e = energy(s)
    t0 = time.time()
    sweep = 0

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
            e = energy(s)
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

# ========== 变量准确率 ==========
def variable_accuracy(s_test, s_ref):
    return float(np.mean(s_test == s_ref))

# ========== 格式化时间 ==========
def fmt_time(t):
    if t < 1:
        return "%.0fms" % (t * 1000)
    return "%.2fs" % t

# ========== 主实验 ==========
configs = [
    {'n': 30,   'density': 0.3,  'seed': 42, 'bnb_time': 120, 'label': '小N-精确解'},
    {'n': 40,   'density': 0.3,  'seed': 42, 'bnb_time': 300, 'label': '小N-精确解'},
    {'n': 1000,  'density': 0.05, 'seed': 42, 'bnb_time': 0,   'label': '大N-SA对比'},
    {'n': 10000, 'density': 0.05, 'seed': 42, 'bnb_time': 0,   'label': '大N-SA对比'},
]

all_results = []

for cfg in configs:
    n = cfg['n']
    density = cfg['density']
    seed = cfg['seed']
    bnb_time = cfg['bnb_time']
    label = cfg['label']

    print("")
    print("=" * 70)
    print("[%s] N = %d, density = %.2f, seed = %d" % (label, n, density, seed))
    print("=" * 70)

    J, h = generate_ising(n, density, seed)
    result = {'n': n, 'density': density, 'seed': seed, 'label': label}

    # ---------- 1. SA-v1（先跑，记录时间） ----------
    print("")
    print("[1/4] SA-v1（迭代消元，量子数=100）...")
    t0 = time.time()
    s_v1, e_v1, res_v1 = solve_with_sa_v1(h, J, verbose=False)
    t_v1 = time.time() - t0
    rounds_v1 = 0
    if res_v1 is not None and hasattr(res_v1, 'round_records'):
        rounds_v1 = len(res_v1.round_records)
    print("  SA-v1: energy=%.4f, 时间=%s, 轮数=%d" % (e_v1, fmt_time(t_v1), rounds_v1))
    result['sa_v1'] = {'energy': e_v1, 'time': t_v1, 'rounds': rounds_v1}

    # ---------- 2. 标准SA（10x时间） ----------
    sa_timeout = max(10, t_v1 * 10)
    print("")
    print("[2/4] 标准SA（%.1fs = 10x SA-v1时间）..." % sa_timeout)
    t0 = time.time()
    s_pure, e_pure, sweeps = solve_pure_sa_timed(J, h, max_time_sec=sa_timeout, seed=seed)
    t_pure = time.time() - t0
    print("  标准SA: energy=%.4f, 步数=%d, 时间=%s" % (e_pure, sweeps, fmt_time(t_pure)))
    result['pure_sa'] = {'energy': e_pure, 'time': t_pure, 'sweeps': sweeps, 'timeout': sa_timeout}

    # ---------- 3. SA-v4 ----------
    print("")
    print("[3/4] SA-v4（迭代消元增强版）...")
    t0 = time.time()
    s_v4, e_v4, res_v4 = solve_with_sa_v4(h, J, verbose=False)
    t_v4 = time.time() - t0
    rounds_v4 = 0
    if res_v4 is not None and hasattr(res_v4, 'round_records'):
        rounds_v4 = len(res_v4.round_records)
    print("  SA-v4: energy=%.4f, 时间=%s, 轮数=%d" % (e_v4, fmt_time(t_v4), rounds_v4))
    result['sa_v4'] = {'energy': e_v4, 'time': t_v4, 'rounds': rounds_v4}

    # ---------- 4. 分支定界（仅小N） ----------
    e_bnb = None
    s_bnb = None
    has_exact = False
    t_bnb = 0
    nodes = 0

    if bnb_time > 0:
        print("")
        print("[4/4] 分支定界（精确求解，限时%d秒）..." % bnb_time)
        s_bnb, e_bnb, nodes, t_bnb = solve_bnb_iterative(
            J, h, time_limit=bnb_time, verbose=True
        )
        has_exact = (nodes > 0) and (t_bnb < bnb_time - 1e-6)
        if has_exact:
            print("  [OK] 精确解: energy=%.4f, 节点数=%d, 时间=%s" % (e_bnb, nodes, fmt_time(t_bnb)))
        else:
            print("  [FAIL] 未找到精确解（节点数=0），将用SA最优结果作为参考")
    else:
        print("")
        print("[4/4] 分支定界：N=%d太大，跳过" % n)

    result['bnb'] = {'energy': e_bnb, 'nodes': nodes, 'time': t_bnb, 'has_exact': has_exact}

    # ---------- 计算变量准确率 ----------
    if has_exact and s_bnb is not None:
        acc_pure = variable_accuracy(s_pure, s_bnb)
        acc_v1   = variable_accuracy(s_v1, s_bnb)
        acc_v4   = variable_accuracy(s_v4, s_bnb)
        gap_pure = (e_pure - e_bnb) / max(abs(e_bnb), 1.0) * 100
        gap_v1   = (e_v1 - e_bnb) / max(abs(e_bnb), 1.0) * 100
        gap_v4   = (e_v4 - e_bnb) / max(abs(e_bnb), 1.0) * 100
        print("")
        print("  >>> 变量准确率（精确解 energy=%.4f）:" % e_bnb)
        print("      标准SA(10x):  准确率=%.2f%%, gap=%+.2f%%, 时间=%s" % (acc_pure*100, gap_pure, fmt_time(t_pure)))
        print("      SA-v1:        准确率=%.2f%%, gap=%+.2f%%, 时间=%s, 轮数=%d" % (acc_v1*100, gap_v1, fmt_time(t_v1), rounds_v1))
        print("      SA-v4:        准确率=%.2f%%, gap=%+.2f%%, 时间=%s, 轮数=%d" % (acc_v4*100, gap_v4, fmt_time(t_v4), rounds_v4))
        result['accuracy'] = {
            'ref_energy': e_bnb,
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
        print("  >>> 无精确解，最优能量=%.4f（相对gap）:" % e_best)
        print("      标准SA(10x):  energy=%.4f, gap=%+.2f%%, 时间=%s" % (e_pure, gap_pure, fmt_time(t_pure)))
        print("      SA-v1:        energy=%.4f, gap=%+.2f%%, 时间=%s, 轮数=%d" % (e_v1, gap_v1, fmt_time(t_v1), rounds_v1))
        print("      SA-v4:        energy=%.4f, gap=%+.2f%%, 时间=%s, 轮数=%d" % (e_v4, gap_v4, fmt_time(t_v4), rounds_v4))
        result['no_exact_ref'] = {
            'best_energy': e_best,
            'pure_sa': {'gap_pct': gap_pure},
            'sa_v1':   {'gap_pct': gap_v1},
            'sa_v4':   {'gap_pct': gap_v4},
        }

    all_results.append(result)

# ========== 保存结果 ==========
import os
timestamp = time.strftime('%Y%m%d_%H%M%S')
out_path = os.path.join(OUTPUT_DIR, 'large_scale_comp_' + timestamp + '.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print("")
print("结果已保存: " + out_path)

# ========== 打印汇总表 ==========
print("")
print("=" * 90)
print("汇总表")
print("=" * 90)

for r in all_results:
    n = r['n']
    label = r['label']
    print("")
    print("--- N=%d (%s) ---" % (n, label))

    if 'accuracy' in r:
        e_ref = r['accuracy']['ref_energy']
        print("  精确解: energy=%.4f" % e_ref)
        print("  %-22s %14s %10s %12s %10s" % ('方法', '能量', 'gap(%)', '变量准确率', '时间'))
        print("  " + "-" * 88)
        pu = r['pure_sa']
        ap = r['accuracy']['pure_sa']
        print("  %-22s %+14.4f %+10.2f %11.2f%% %10s" % ('标准SA（10x）', pu['energy'], ap['gap_pct'], ap['accuracy']*100, fmt_time(pu['time'])))
        v1 = r['sa_v1']
        a1 = r['accuracy']['sa_v1']
        print("  %-22s %+14.4f %+10.2f %11.2f%% %10s" % ('SA-v1', v1['energy'], a1['gap_pct'], a1['accuracy']*100, fmt_time(v1['time'])))
        v4 = r['sa_v4']
        a4 = r['accuracy']['sa_v4']
        print("  %-22s %+14.4f %+10.2f %11.2f%% %10s" % ('SA-v4', v4['energy'], a4['gap_pct'], a4['accuracy']*100, fmt_time(v4['time'])))
    else:
        e_best = r['no_exact_ref']['best_energy']
        print("  无精确解，最优能量=%.4f（各方法相对gap）" % e_best)
        print("  %-22s %14s %10s %10s %8s" % ('方法', '能量', 'gap(%)', '时间', '轮数'))
        print("  " + "-" * 88)
        pu = r['pure_sa']
        g1 = r['no_exact_ref']['pure_sa']['gap_pct']
        print("  %-22s %+14.4f %+10.2f %10s %8s" % ('标准SA（10x）', pu['energy'], g1, fmt_time(pu['time']), '-'))
        v1 = r['sa_v1']
        g2 = r['no_exact_ref']['sa_v1']['gap_pct']
        print("  %-22s %+14.4f %+10.2f %10s %8d" % ('SA-v1', v1['energy'], g2, fmt_time(v1['time']), v1['rounds']))
        v4 = r['sa_v4']
        g4 = r['no_exact_ref']['sa_v4']['gap_pct']
        print("  %-22s %+14.4f %+10.2f %10s %8d" % ('SA-v4', v4['energy'], g4, fmt_time(v4['time']), v4['rounds']))

print("")
print("完成。结果文件: " + out_path)
