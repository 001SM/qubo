"""SA benchmark 运行脚本（精简版，避免N太大导致超时）"""
import sys, os, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, r'D:\玻色\合并退火')
from experiment_large_ising import generate_random_ising, qubo_energy, simulated_annealing
from sa_iterative_v1 import sa_iterative_v1
from sa_iterative_v4 import sa_iterative_v4

OUTPUT_DIR = r'D:\中间产物'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def pure_sa_solve(linear, quadratic, n_runs=5, steps_multiplier=300):
    n = len(linear)
    max_steps = max(n * steps_multiplier, 30000)
    T_start, T_end = 5.0, 0.001
    cooling_rate = (T_end / T_start) ** (1.0 / max_steps)
    t0 = time.time()
    best_e = float('inf')
    best_bits = None
    for r in range(n_runs):
        res = simulated_annealing(linear, quadratic, T_start=T_start, T_end=T_end,
            cooling_rate=cooling_rate, steps_per_temp=1, max_steps=max_steps,
            seed=42 + r * 1000, verbose=False)
        if res.best_energy < best_e:
            best_e = res.best_energy
            best_bits = res.best_bits.copy()
    return best_bits, best_e, time.time() - t0

def brute_force(linear, quadratic):
    n = len(linear)
    best_e = float('inf')
    for k in range(1 << n):
        bits = np.array([(k >> i) & 1 for i in range(n)], dtype=int)
        e = qubo_energy(bits, linear, quadratic)
        if e < best_e:
            best_e = e
    return best_e

# 测试用例: (N, density, n_seeds)
TEST_CASES = [
    (20,  0.3,  3),
    (50,  0.1,  3),
    (100, 0.05, 3),
    (200, 0.03, 2),
    (500, 0.02, 1),
]

print("方法对比: Pure-SA vs SA-v1-basic vs SA-v4-boost+dynamic")
print("=" * 80)

rows = []   # 用于绘图

for N, density, n_seeds in TEST_CASES:
    print(f"\n--- N={N}, density={density} ---")
    
    ps_es, ps_ts = [], []
    v1_es, v1_ts, v1_rs = [], [], []
    v4_es, v4_ts, v4_rs = [], [], []
    bf_es = []

    for seed_idx in range(n_seeds):
        seed = 42 + seed_idx * 77
        linear, quadratic = generate_random_ising(N, density=density, seed=seed)
        
        # Brute force (仅N<=20)
        if N <= 20:
            bf_e = brute_force(linear, quadratic)
            bf_es.append(bf_e)
        
        # Pure-SA
        _, ps_e, ps_t = pure_sa_solve(linear, quadratic)
        ps_es.append(ps_e); ps_ts.append(ps_t)
        
        # SA-v1
        r1 = sa_iterative_v1(linear, quadratic, vote_rounds=20, sa_steps_per_n=100, verbose=False, base_seed=seed)
        v1_es.append(r1.total_energy); v1_ts.append(r1.total_time)
        v1_rs.append(len(r1.round_records))
        
        # SA-v4
        r4 = sa_iterative_v4(linear, quadratic, boost_alpha=1.0, vote_rounds=None, verbose=False, base_seed=seed)
        v4_es.append(r4.total_energy); v4_ts.append(r4.total_time)
        v4_rs.append(len(r4.round_records))
        
        print(f"  seed={seed}: pure_sa={ps_e:.2f}({ps_t:.1f}s) "
              f"v1={r1.total_energy:.2f}({r1.total_time:.1f}s,{len(r1.round_records)}R) "
              f"v4={r4.total_energy:.2f}({r4.total_time:.1f}s,{len(r4.round_records)}R)"
              + (f" bf={bf_e:.2f}" if N<=20 else ""))
    
    # 参考能量（取最优）
    ref_e = min(np.mean(ps_es), np.mean(v1_es), np.mean(v4_es))
    if bf_es:
        ref_e = np.mean(bf_es)
    
    def gap(e): 
        return (e - ref_e) / abs(ref_e) * 100 if abs(ref_e) > 1e-6 else 0
    
    rows.append({
        'N': N, 'density': density,
        'ref_e': ref_e,
        'bf_e':  np.mean(bf_es) if bf_es else None,
        'ps_e':  np.mean(ps_es),  'ps_t':  np.mean(ps_ts),
        'v1_e':  np.mean(v1_es),  'v1_t':  np.mean(v1_ts),  'v1_r': np.mean(v1_rs),
        'v4_e':  np.mean(v4_es),  'v4_t':  np.mean(v4_ts),  'v4_r': np.mean(v4_rs),
        'ps_gap': gap(np.mean(ps_es)),
        'v1_gap': gap(np.mean(v1_es)),
        'v4_gap': gap(np.mean(v4_es)),
    })
    
    print(f"  平均: pure_sa gap={gap(np.mean(ps_es)):+.1f}% t={np.mean(ps_ts):.1f}s  "
          f"v1 gap={gap(np.mean(v1_es)):+.1f}% t={np.mean(v1_ts):.1f}s {np.mean(v1_rs):.1f}轮  "
          f"v4 gap={gap(np.mean(v4_es)):+.1f}% t={np.mean(v4_ts):.1f}s {np.mean(v4_rs):.1f}轮")

# ─── 生成对比图 ───────────────────────────────────────────────
Ns     = [r['N'] for r in rows]
ps_gap = [r['ps_gap'] for r in rows]
v1_gap = [r['v1_gap'] for r in rows]
v4_gap = [r['v4_gap'] for r in rows]
ps_t   = [r['ps_t']   for r in rows]
v1_t   = [r['v1_t']   for r in rows]
v4_t   = [r['v4_t']   for r in rows]
v1_r   = [r['v1_r']   for r in rows]
v4_r   = [r['v4_r']   for r in rows]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("SA Iterative Elimination: v1-Basic vs v4-Boost+Dynamic vs Pure-SA", fontsize=13, fontweight='bold')

colors = {'Pure-SA': '#1f77b4', 'SA-v1': '#ff7f0e', 'SA-v4': '#2ca02c'}

# 图1: 能量gap（越低越好）
ax = axes[0, 0]
ax.plot(Ns, ps_gap, 'o-', color=colors['Pure-SA'], lw=2, ms=8, label='Pure-SA')
ax.plot(Ns, v1_gap, 's-', color=colors['SA-v1'], lw=2, ms=8, label='SA-v1 (basic)')
ax.plot(Ns, v4_gap, '^-', color=colors['SA-v4'], lw=2, ms=8, label='SA-v4 (boost+dyn)')
ax.axhline(0, color='gray', ls='--', alpha=0.5, label='Optimal (0%)')
ax.set_xlabel("N (variables)"); ax.set_ylabel("Energy Gap vs Best (%)")
ax.set_title("Solution Quality: Energy Gap (lower = better)")
ax.legend(); ax.grid(True, alpha=0.3)

# 图2: 运行时间（对数坐标）
ax = axes[0, 1]
ax.plot(Ns, ps_t, 'o-', color=colors['Pure-SA'], lw=2, ms=8, label='Pure-SA')
ax.plot(Ns, v1_t, 's-', color=colors['SA-v1'],  lw=2, ms=8, label='SA-v1 (basic)')
ax.plot(Ns, v4_t, '^-', color=colors['SA-v4'],  lw=2, ms=8, label='SA-v4 (boost+dyn)')
ax.set_xlabel("N (variables)"); ax.set_ylabel("Time (s)")
ax.set_title("Computation Time (log scale)")
ax.set_yscale('log'); ax.legend(); ax.grid(True, alpha=0.3)

# 图3: 迭代轮数
ax = axes[1, 0]
ax.plot(Ns, v1_r, 's-', color=colors['SA-v1'],  lw=2, ms=8, label='SA-v1 (basic)')
ax.plot(Ns, v4_r, '^-', color=colors['SA-v4'],  lw=2, ms=8, label='SA-v4 (boost+dyn)')
ax.set_xlabel("N (variables)"); ax.set_ylabel("Number of Rounds")
ax.set_title("Elimination Rounds")
ax.legend(); ax.grid(True, alpha=0.3)

# 图4: 质量/时间综合评分（雷达代替——这里用柱状图）
ax = axes[1, 1]
x = np.arange(len(Ns))
w = 0.25
# 评分 = 1/(1+gap/100) — gap越小越好
ps_score = [1/(1+max(g,0)/100) for g in ps_gap]
v1_score = [1/(1+max(g,0)/100) for g in v1_gap]
v4_score = [1/(1+max(g,0)/100) for g in v4_gap]
ax.bar(x-w,   ps_score, w, color=colors['Pure-SA'], alpha=0.8, label='Pure-SA')
ax.bar(x,     v1_score, w, color=colors['SA-v1'],   alpha=0.8, label='SA-v1 (basic)')
ax.bar(x+w,   v4_score, w, color=colors['SA-v4'],   alpha=0.8, label='SA-v4 (boost+dyn)')
ax.set_xticks(x); ax.set_xticklabels([str(n) for n in Ns])
ax.set_xlabel("N (variables)"); ax.set_ylabel("Quality Score  1/(1+gap)")
ax.set_title("Solution Quality Score (higher = better)")
ax.set_ylim(0, 1.1); ax.legend(); ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
out = os.path.join(OUTPUT_DIR, 'sa_benchmark.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\n图表已保存: {out}")

# 文字报告
report = ["SA迭代消元 vs Pure-SA 对比报告", "="*70, ""]
report.append(f"{'N':>6}  {'方法':<22}  {'能量gap%':>8}  {'时间(s)':>8}  {'轮数':>5}")
report.append("-" * 60)
for r in rows:
    N = r['N']
    if r['bf_e']:
        report.append(f"{'N='+str(N):>6}  {'Brute-Force(GT)' :<22}  {'0.00%':>8}  {'--':>8}  {'--':>5}")
    report.append(f"{'N='+str(N):>6}  {'Pure-SA (5runs)'  :<22}  {r['ps_gap']:+8.2f}%  {r['ps_t']:8.2f}  {'1':>5}")
    report.append(f"{'N='+str(N):>6}  {'SA-v1 (fixed20)'  :<22}  {r['v1_gap']:+8.2f}%  {r['v1_t']:8.2f}  {r['v1_r']:>5.1f}")
    report.append(f"{'N='+str(N):>6}  {'SA-v4 (dyn+boost)':<22}  {r['v4_gap']:+8.2f}%  {r['v4_t']:8.2f}  {r['v4_r']:>5.1f}")
    report.append("")

with open(os.path.join(OUTPUT_DIR, 'sa_benchmark_report.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(report))
print("报告已保存:", os.path.join(OUTPUT_DIR, 'sa_benchmark_report.txt'))
