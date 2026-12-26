"""
V6 vs 经典SA对比测试（v2 - 经典SA充分退火版）
================================================
修正：经典SA大幅增加步数和配置，确保充分退火。
V6 N=2000 用 sub_sa_runs=50（500次需32+小时不现实）。

测试规模：N=200, N=2000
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
    """
    经典SA：全图直接退火，充分多组条件取最优。
    
    充分退火策略：
      - 多种步数（N*200, N*500, N*1000）
      - 5种初始解
      - 3种冷却方式
      - 部分reheat
      - 总计约45组配置
    """
    N = len(linear)
    nb = _make_neighbor_list(quadratic)

    # 步数配置 - 充分退火
    if N <= 500:
        step_cfgs = [N * 200, N * 500, N * 1000]
    else:
        step_cfgs = [N * 200, N * 500]
    
    configs = []
    for steps in step_cfgs:
        for init_mode in range(5):       # 5种初始解
            for cooling in range(3):      # 3种冷却
                reheat = steps // 3 if (cooling == 2) else 0
                seed = 42 + init_mode * 97 + cooling * 31 + steps % 999
                # 温度变化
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


def run_test(N, seed=42, v6_sub_sa_runs=500):
    print(f"\n{'#'*70}")
    print(f"# N = {N}, V6 sub_sa_runs = {v6_sub_sa_runs}")
    print(f"{'#'*70}")

    h, J = generate_problem(N, density=0.15, seed=seed)
    print(f"  问题生成完成: {N} 变量, 密度 0.15")

    # ── 经典SA ──
    print(f"\n{'='*50}")
    print(f"经典SA（全图充分退火）")
    print(f"{'='*50}")
    cls_bits, cls_energy, cls_time = classical_sa_full(h, J, verbose=True)

    # ── V6 ──
    print(f"\n{'='*50}")
    print(f"V6（分区+合并图, sub_sa_runs={v6_sub_sa_runs}, merge_steps=300, 阈值=0.80）")
    print(f"{'='*50}")
    t0 = time.time()
    v6_bits, v6_energy, v6_res = solve_with_sa_v6(
        h, J, verbose=True,
        max_qubits=20,
        n_repeats=15,
        sub_sa_runs=v6_sub_sa_runs,
        sub_sa_steps=80,
        merge_sa_steps=300,
        consensus_threshold=0.80,
        confidence_offset=0.12,
    )
    v6_time = time.time() - t0
    v6_rounds = len(v6_res.round_records)

    # ── 汇总 ──
    gap = v6_energy - cls_energy
    gap_pct = abs(gap) / (abs(cls_energy) + 1e-12) * 100

    print(f"\n{'='*50}")
    print(f"对比结果 (N={N})")
    print(f"{'='*50}")
    print(f"  经典SA:  能量={cls_energy:.4f}  时间={cls_time:.2f}s")
    print(f"  V6:      能量={v6_energy:.4f}  时间={v6_time:.2f}s  轮数={v6_rounds}")
    print(f"  能量差:  {gap:+.4f}  ({gap_pct:.1f}%)")
    winner = "V6更优" if v6_energy < cls_energy else "经典SA更优"
    print(f"  胜者:    {winner}")
    print(f"  时间比:  V6/经典 = {v6_time/cls_time:.1f}x")

    return {
        'N': N,
        'v6_runs': v6_sub_sa_runs,
        'cls_energy': cls_energy,
        'cls_time': cls_time,
        'v6_energy': v6_energy,
        'v6_time': v6_time,
        'v6_rounds': v6_rounds,
        'gap': gap,
        'gap_pct': gap_pct,
    }


if __name__ == "__main__":
    results = []

    # N=200, V6 sub_sa_runs=500
    print("=" * 70)
    print("测试1: N=200, V6 sub_sa_runs=500, 经典SA充分退火")
    print("=" * 70)
    r200 = run_test(200, seed=42, v6_sub_sa_runs=500)
    results.append(r200)

    # N=2000, V6 sub_sa_runs=50（500次需32+小时）
    print(f"\n\n{'='*70}")
    print("测试2: N=2000, V6 sub_sa_runs=50（500次不现实）")
    print(f"{'='*70}")
    r2000 = run_test(2000, seed=42, v6_sub_sa_runs=50)
    results.append(r2000)

    # ── 最终汇总 ──
    print(f"\n\n{'='*70}")
    print("最终汇总")
    print(f"{'='*70}")
    hdr = f"{'N':>6} | {'V6runs':>6} | {'经典SA能量':>14} | {'经典SA时间':>12} | {'V6能量':>14} | {'V6时间':>12} | {'能量差%':>8} | {'胜者':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        winner = "V6" if r['v6_energy'] < r['cls_energy'] else "经典SA"
        print(f"{r['N']:>6} | {r['v6_runs']:>6} | {r['cls_energy']:>14.2f} | {r['cls_time']:>10.1f}s | {r['v6_energy']:>14.2f} | {r['v6_time']:>10.1f}s | {r['gap_pct']:>7.1f}% | {winner:>8}")
