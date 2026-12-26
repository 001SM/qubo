"""
对比：分支定界（精确解） vs Pure-SA vs SA-v1 vs SA-v4
计算变量准确率（与精确解相比，每个bit正确的比例）
"""

import sys, time, json
import numpy as np

sys.path.append('D:\\玻色\\合并退火')

# ========== 导入各求解器 ==========
from sa_iterative_v1 import solve_with_sa_v1, sa_iterative_v1
from sa_iterative_v4 import solve_with_sa_v4, sa_iterative_v4
from branch_and_bound import solve_bnb_iterative

# ========== Pure-SA（直接退火整个图） ==========
def solve_pure_sa(J, h, n_sweeps=2000, seed=None):
    if seed is not None:
        np.random.seed(seed)
    n = J.shape[0]
    s = np.random.choice([-1, 1], size=n)
    def energy(s):
        return float(np.dot(s.T, np.dot(J, s))) + float(np.dot(h, s))
    best_s = s.copy()
    best_e = energy(s)
    for sweep in range(n_sweeps):
        i = np.random.randint(n)
        delta = 2 * s[i] * (h[i] + np.sum(J[i, :] * s) - J[i, i] * s[i])
        if delta < 0 or np.random.random() < np.exp(-delta * 2.0 / max(0.01, 1.0 - sweep / n_sweeps)):
            s[i] = -s[i]
            e = energy(s)
            if e < best_e:
                best_e = e
                best_s = s.copy()
    return best_s, best_e

# ========== 生成Ising问题 ==========
def generate_ising(n, density=0.05, seed=42, J_range=2.0, h_range=1.0):
    np.random.seed(seed)
    J = np.zeros((n, n))
    n_edges = int(n * (n - 1) * density / 2)
    pairs = []
    while len(pairs) < n_edges:
        i, j = np.random.randint(0, n, 2)
        if i != j and (min(i,j), max(i,j)) not in pairs:
            pairs.append((min(i,j), max(i,j)))
    for i, j in pairs:
        J[i, j] = (np.random.rand() - 0.5) * J_range
        J[j, i] = J[i, j]
    h = (np.random.rand(n) - 0.5) * h_range
    true_bits = np.random.choice([-1, 1], size=n, p=[0.5, 0.5])
    return J, h, true_bits

# ========== 变量准确率 ==========
def variable_accuracy(s_test, s_ref):
    """与参考解相比，每个变量赋值正确的比例"""
    return float(np.mean(s_test == s_ref))

# ========== 主实验 ==========
OUTPUT_DIR = 'D:\\中间产物'

configs = [
    {'n': 20,  'density': 0.05, 'seed': 42,  'bnb_time': 30},
    {'n': 30,  'density': 0.05, 'seed': 42,  'bnb_time': 60},
    {'n': 50,  'density': 0.05, 'seed': 42,  'bnb_time': 120},
    # N=100 分支定界太慢，仅做SA对比（以SA-v1结果为"参考"）
]

all_results = []

for cfg in configs:
    n = cfg['n']
    density = cfg['density']
    seed = cfg['seed']
    bnb_time = cfg['bnb_time']

    print(f"\n{'='*60}")
    print(f"N = {n}, density = {density}, seed = {seed}")
    print(f"{'='*60}")

    J, h, true_bits = generate_ising(n, density, seed)

    # ---------- 1. 分支定界（精确解） ----------
    print(f"\n[1/4] 分支定界（精确求解）...")
    s_bnb, e_bnb, nodes, t_bnb = solve_bnb_iterative(
        J, h, time_limit=bnb_time, verbose=True
    )
    bnb_exact = (nodes > 0) and (t_bnb < bnb_time - 1e-6)  # 探索了节点且未触超时才算精确解
    print(f"  分支定界: energy={e_bnb:.4f}, 时间={t_bnb:.2f}s, 节点数={nodes}")

    # 以分支定界结果为参考（精确解）
    s_ref = s_bnb
    e_ref = e_bnb
    ref_method = 'BNB精确解'

    # ---------- 2. Pure-SA ----------
    print(f"\n[2/4] Pure-SA（直接退火）...")
    t0 = time.time()
    s_pure, e_pure = solve_pure_sa(J, h, n_sweeps=max(2000, n*20), seed=seed)
    t_pure = time.time() - t0
    acc_pure = variable_accuracy(s_pure, s_ref)
    gap_pure = (e_pure - e_ref) / max(abs(e_ref), 1.0) * 100
    print(f"  Pure-SA:  energy={e_pure:.4f}, gap={gap_pure:+.2f}%, 变量准确率={acc_pure:.2%}, 时间={t_pure:.2f}s")

    # ---------- 3. SA-v1（迭代消元） ----------
    print(f"\n[3/4] SA-v1（迭代消元）...")
    t0 = time.time()
    # solve_with_sa_v1(linear, quadratic) : linear=h(一维), quadratic=J(二维)
    s_v1, e_v1, res_v1 = solve_with_sa_v1(h, J, verbose=False)
    t_v1 = time.time() - t0
    rounds_v1 = len(res_v1.round_records)
    acc_v1 = variable_accuracy(2 * np.asarray(s_v1, dtype=np.int8) - 1, s_ref)
    gap_v1 = (e_v1 - e_ref) / max(abs(e_ref), 1.0) * 100
    print(f"  SA-v1:   energy={e_v1:.4f}, gap={gap_v1:+.2f}%, 变量准确率={acc_v1:.2%}, 时间={t_v1:.2f}s, 轮数={rounds_v1}")

    # ---------- 4. SA-v4（迭代消元增强版） ----------
    print(f"\n[4/4] SA-v4（迭代消元增强版）...")
    t0 = time.time()
    # solve_with_sa_v4(linear, quadratic) : linear=h(一维), quadratic=J(二维)
    s_v4, e_v4, res_v4 = solve_with_sa_v4(h, J, verbose=False)
    t_v4 = time.time() - t0
    rounds_v4 = len(res_v4.round_records)
    acc_v4 = variable_accuracy(2 * np.asarray(s_v4, dtype=np.int8) - 1, s_ref)
    gap_v4 = (e_v4 - e_ref) / max(abs(e_ref), 1.0) * 100
    print(f"  SA-v4:   energy={e_v4:.4f}, gap={gap_v4:+.2f}%, 变量准确率={acc_v4:.2%}, 时间={t_v4:.2f}s, 轮数={rounds_v4}")

    # 汇总
    result = {
        'n': n,
        'density': density,
        'seed': seed,
        'bnb_nodes': nodes,
        'bnb_time': t_bnb,
        'bnb_energy': e_bnb,
        'pure_sa': {'energy': e_pure, 'gap_pct': gap_pure, 'accuracy': acc_pure, 'time': t_pure},
        'sa_v1': {'energy': e_v1, 'gap_pct': gap_v1, 'accuracy': acc_v1, 'time': t_v1, 'rounds': rounds_v1},
        'sa_v4': {'energy': e_v4, 'gap_pct': gap_v4, 'accuracy': acc_v4, 'time': t_v4, 'rounds': rounds_v4},
    }
    all_results.append(result)

    print(f"\n>>> 汇总（参考解 = {ref_method}, energy={e_ref:.4f}）:")
    print(f"    方法        能量       gap(%)  变量准确率  时间(s)  轮数")
    print(f"    分支定界    {e_bnb:+.4f}  {0.0:+.2f}%  {1.0:.2%}     {t_bnb:.2f}   -")
    print(f"    Pure-SA     {e_pure:+.4f}  {gap_pure:+.2f}%  {acc_pure:.2%}     {t_pure:.2f}   -")
    print(f"    SA-v1      {e_v1:+.4f}  {gap_v1:+.2f}%  {acc_v1:.2%}     {t_v1:.2f}   {rounds_v1}")
    print(f"    SA-v4      {e_v4:+.4f}  {gap_v4:+.2f}%  {acc_v4:.2%}     {t_v4:.2f}   {rounds_v4}")

# ========== 保存结果 ==========
import os
timestamp = time.strftime('%Y%m%d_%H%M%S')
out_path = os.path.join(OUTPUT_DIR, 'bnb_comparison_' + timestamp + '.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存: {out_path}")

# ========== 打印汇总表 ==========
print(f"\n\n{'='*80}")
print("汇总表：变量准确率（与分支定界精确解相比）")
print(f"{'='*80}")
print(f"{'N':<6} {'方法':<12} {'能量':>12} {'gap(%)':>8} {'变量准确率':>10} {'时间(s)':>8} {'轮数':>6}")
print("-" * 80)
for r in all_results:
    n = r['n']
    print(f"{n:<6} {'分支定界':<12} {r['bnb_energy']:>+12.4f} {'0.00':>8} {'100.00%':>10} {r['bnb_time']:>8.2f} {'-':>6}")
    print(f"{'':<6} {'Pure-SA':<12} {r['pure_sa']['energy']:>+12.4f} {r['pure_sa']['gap_pct']:>+8.2f} {r['pure_sa']['accuracy']:>9.2%} {r['pure_sa']['time']:>8.2f} {'-':>6}")
    print(f"{'':<6} {'SA-v1':<12} {r['sa_v1']['energy']:>+12.4f} {r['sa_v1']['gap_pct']:>+8.2f} {r['sa_v1']['accuracy']:>9.2%} {r['sa_v1']['time']:>8.2f} {r['sa_v1']['rounds']:>6}")
    print(f"{'':<6} {'SA-v4':<12} {r['sa_v4']['energy']:>+12.4f} {r['sa_v4']['gap_pct']:>+8.2f} {r['sa_v4']['accuracy']:>9.2%} {r['sa_v4']['time']:>8.2f} {r['sa_v4']['rounds']:>6}")
    print()

print(f"\n变量准确率说明：与分支定界求得的精确最优解相比，各方法求得的每个变量赋值正确的比例。")
print(f"100% = 完全吻合精确解；0% = 完全相反（实际最低约50%，随机猜测水平）。")
