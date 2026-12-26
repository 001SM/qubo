"""
V6 vs 经典SA对比测试（v3 - 分步执行）
=====================================
N=200: 经典SA充分退火（V6结果已知: -302.23, 11509s, 14轮）
N=2000: 经典SA + V6(sub_sa_runs=50)
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END
from sa_iterative_v6 import solve_with_sa_v6


def generate_problem(N, density=0.15, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4
    return h, J


def classical_sa_full(linear, quadratic, verbose=True):
    """经典SA：全图直接退火，充分多组条件取最优。"""
    N = len(linear)
    nb = _make_neighbor_list(quadratic)

    if N <= 500:
        step_cfgs = [N * 200, N * 500, N * 1000]
    else:
        step_cfgs = [N * 200, N * 500]
    
    configs = []
    for steps in step_cfgs:
        for init_mode in range(5):
            for cooling in range(3):
                reheat = steps // 3 if (cooling == 2) else 0
                seed = 42 + init_mode * 97 + cooling * 31 + steps % 999
                ts = SA_T_START * (0.8 + 0.4 * ((init_mode * 13) % 10) / 10.0)
                ts = max(ts, SA_T_END * 10)
                configs.append({
                    'steps': steps,
                    'init_mode': init_mode,
                    'cooling_type': cooling,
                    'reheat_interval': reheat,
                    'seed': seed,
                    'T_start': ts,
                    'T_end': SA_T_END,
                })

    if verbose:
        print(f"  经典SA: {len(configs)} 组配置, N={N}")
        print(f"  步数范围: {min(c['steps'] for c in configs)} ~ {max(c['steps'] for c in configs)}")

    best_bits = None
    best_energy = float('inf')
    t0 = time.time()

    for i, cfg in enumerate(configs):
        bits, e = _run_sa_single(
            linear, nb,
            cfg['T_start'], cfg['T_end'], cfg['steps'],
            seed=cfg['seed'],
            init_mode=cfg['init_mode'],
            cooling_type=cfg['cooling_type'],
            reheat_interval=cfg['reheat_interval'],
        )
        if e < best_energy:
            best_energy = e
            best_bits = bits.copy()
        if verbose and (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"    进度: {i+1}/{len(configs)}  当前最优: {best_energy:.2f}  耗时: {elapsed:.1f}s")

    total_time = time.time() - t0
    if verbose:
        print(f"  经典SA完成: 最优能量={best_energy:.4f}  耗时={total_time:.2f}s")
    return best_bits, best_energy, total_time


# ═══════════════════════════════════════
# 第1步：经典SA 充分退火（N=200 + N=2000）
# ═══════════════════════════════════════
print("=" * 70)
print("第1步：经典SA充分退火")
print("=" * 70)

# N=200
print("\n--- N=200 经典SA ---")
h200, J200 = generate_problem(200, seed=42)
cls200_bits, cls200_energy, cls200_time = classical_sa_full(h200, J200, verbose=True)

# N=2000
print("\n--- N=2000 经典SA ---")
h2000, J2000 = generate_problem(2000, seed=42)
cls2000_bits, cls2000_energy, cls2000_time = classical_sa_full(h2000, J2000, verbose=True)

# ═══════════════════════════════════════
# 第2步：V6 N=2000（sub_sa_runs=50）
# ═══════════════════════════════════════
print(f"\n{'='*70}")
print("第2步：V6 N=2000 (sub_sa_runs=50, merge_steps=300, 阈值=0.80)")
print(f"{'='*70}")

t0 = time.time()
v6_2000_bits, v6_2000_energy, v6_2000_res = solve_with_sa_v6(
    h2000, J2000, verbose=True,
    max_qubits=20,
    n_repeats=15,
    sub_sa_runs=50,
    sub_sa_steps=80,
    merge_sa_steps=300,
    consensus_threshold=0.80,
    confidence_offset=0.12,
)
v6_2000_time = time.time() - t0
v6_2000_rounds = len(v6_2000_res.round_records)

# ═══════════════════════════════════════
# 第3步：汇总
# ═══════════════════════════════════════
# V6 N=200 结果（来自上一次运行）
v6_200_energy = -302.2252
v6_200_time = 11509.49
v6_200_rounds = 14

print(f"\n\n{'='*70}")
print("最终汇总")
print(f"{'='*70}")

results = [
    {'N': 200, 'v6_runs': 500, 'cls_e': cls200_energy, 'cls_t': cls200_time,
     'v6_e': v6_200_energy, 'v6_t': v6_200_time, 'v6_r': v6_200_rounds},
    {'N': 2000, 'v6_runs': 50, 'cls_e': cls2000_energy, 'cls_t': cls2000_time,
     'v6_e': v6_2000_energy, 'v6_t': v6_2000_time, 'v6_r': v6_2000_rounds},
]

hdr = f"{'N':>6} | {'V6runs':>6} | {'经典SA能量':>14} | {'经典SA时间':>12} | {'V6能量':>14} | {'V6时间':>12} | {'V6轮数':>6} | {'能量差%':>8} | {'胜者':>8}"
print(hdr)
print("-" * len(hdr))
for r in results:
    gap = r['v6_e'] - r['cls_e']
    gap_pct = abs(gap) / (abs(r['cls_e']) + 1e-12) * 100
    winner = "V6" if r['v6_e'] < r['cls_e'] else "经典SA"
    print(f"{r['N']:>6} | {r['v6_runs']:>6} | {r['cls_e']:>14.2f} | {r['cls_t']:>10.1f}s | {r['v6_e']:>14.2f} | {r['v6_t']:>10.1f}s | {r['v6_r']:>6} | {gap_pct:>7.1f}% | {winner:>8}")

# 详细对比
print(f"\n详细分析:")
for r in results:
    gap = r['v6_e'] - r['cls_e']
    gap_pct = abs(gap) / (abs(r['cls_e']) + 1e-12) * 100
    time_ratio = r['v6_t'] / r['cls_t']
    winner = "V6" if r['v6_e'] < r['cls_e'] else "经典SA"
    print(f"\n  N={r['N']} (V6 sub_sa_runs={r['v6_runs']}):")
    print(f"    经典SA: {r['cls_e']:.2f} ({r['cls_t']:.1f}s)")
    print(f"    V6:     {r['v6_e']:.2f} ({r['v6_t']:.1f}s, {r['v6_r']}轮)")
    print(f"    能量差: {gap:+.2f} ({gap_pct:.1f}%)")
    print(f"    时间比: V6/经典 = {time_ratio:.1f}x")
    print(f"    胜者: {winner}")
