"""
V6 vs 经典SA对比测试（修正版）
==============================
经典SA：全图直接退火，多组条件取最优（精简配置，快速运行）
V6：分区+合并图，子图退火500次，合并图退火300步，置信度0.80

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


def classical_sa(linear, quadratic, verbose=True):
    """
    经典SA：全图直接退火，精简多组条件取最优。
    配置数≈20组（原来81组，大幅精简）。
    """
    N = len(linear)
    nb = _make_neighbor_list(quadratic)

    # 精简配置：3种步数 × 3种init × 2种cooling + 少量reheat
    step_cfgs = [N * 100]
    if N <= 500:
        step_cfgs.append(N * 300)
    # 不跑N*500（太慢）

    configs = []
    for steps in step_cfgs:
        for init_mode in [0, 1, 3]:       # 随机、全0、贪心
            for cooling in [0, 2]:          # 指数、S型
                configs.append({
                    'steps': steps,
                    'init_mode': init_mode,
                    'cooling_type': cooling,
                    'reheat_interval': 0,
                    'seed': 42 + init_mode * 97 + cooling * 31,
                    'T_start': SA_T_START,
                    'T_end': SA_T_END,
                })
        # 加1组reheat
        configs.append({
            'steps': N * 100,
            'init_mode': 0,
            'cooling_type': 0,
            'reheat_interval': max(1000, N * 10),
            'seed': 9999,
            'T_start': SA_T_START,
            'T_end': SA_T_END,
        })

    if verbose:
        print(f"  经典SA: {len(configs)} 组配置, N={N}, 步数={[c['steps'] for c in configs[:3]]}...")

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
        if verbose and (i + 1) % 5 == 0:
            elapsed = time.time() - t0
            print(f"    进度: {i+1}/{len(configs)}  当前最优: {best_energy:.2f}  耗时: {elapsed:.1f}s")

    total_time = time.time() - t0
    if verbose:
        print(f"  经典SA完成: 最优能量={best_energy:.4f}  耗时={total_time:.2f}s")
    return best_bits, best_energy, total_time


def run_test(N, seed=42, skip_v6=False):
    print(f"\n{'#'*70}")
    print(f"# N = {N}")
    print(f"{'#'*70}")

    h, J = generate_problem(N, density=0.15, seed=seed)
    print(f"  问题生成完成: {N} 变量, 密度 0.15")

    # ── 经典SA ──
    print(f"\n{'='*50}")
    print(f"经典SA（全图充分退火）")
    print(f"{'='*50}")
    cls_bits, cls_energy, cls_time = classical_sa(h, J, verbose=True)

    # ── V6 ──
    v6_energy = float('nan')
    v6_time = float('nan')
    v6_rounds = -1
    if not skip_v6:
        print(f"\n{'='*50}")
        print(f"V6（分区+合并图, sub_sa_runs=500, merge_steps=300, 阈值=0.80）")
        print(f"  [警告] sub_sa_runs=500 每子图，N={N} 可能很慢")
        print(f"{'='*50}")
        t0 = time.time()
        v6_bits, v6_energy, v6_res = solve_with_sa_v6(
            h, J, verbose=True,
            max_qubits=20,
            n_repeats=15,
            sub_sa_runs=500,
            sub_sa_steps=80,
            merge_sa_steps=300,
            consensus_threshold=0.80,
            confidence_offset=0.12,
        )
        v6_time = time.time() - t0
        v6_rounds = len(v6_res.round_records)
    else:
        print(f"\n{'='*50}")
        print(f"V6: 跳过（N={N} 时 sub_sa_runs=500 太慢）")
        print(f"{'='*50}")

    # ── 汇总 ──
    print(f"\n{'='*50}")
    print(f"对比结果 (N={N})")
    print(f"{'='*50}")
    print(f"  经典SA:  能量={cls_energy:.4f}  时间={cls_time:.2f}s")
    if not skip_v6:
        gap = v6_energy - cls_energy
        gap_pct = abs(gap) / (abs(cls_energy) + 1e-12) * 100
        print(f"  V6:      能量={v6_energy:.4f}  时间={v6_time:.2f}s  轮数={v6_rounds}")
        print(f"  能量差:  {gap:+.4f}  ({gap_pct:.1f}%)")
        print(f"  V6/经典时间比: {v6_time/cls_time:.2f}x")
    else:
        print(f"  V6:      已跳过")

    return {
        'N': N,
        'cls_energy': cls_energy,
        'cls_time': cls_time,
        'v6_energy': v6_energy if not skip_v6 else float('nan'),
        'v6_time': v6_time if not skip_v6 else float('nan'),
        'v6_rounds': v6_rounds,
    }


if __name__ == "__main__":
    results = []

    # N=200（V6可跑，但sub_sa_runs=500会比较慢）
    print("提示：V6 sub_sa_runs=500 每子图，N=200 预计 5-15 分钟")
    r200 = run_test(200, seed=42, skip_v6=False)
    results.append(r200)

    # N=2000（V6 sub_sa_runs=500 太慢，跳过V6或用户确认）
    print(f"\n\n{'='*70}")
    print("N=2000：V6 sub_sa_runs=500 预计需要数小时，跳过V6部分")
    print(f"{'='*70}")
    r2000 = run_test(2000, seed=42, skip_v6=True)
    results.append(r2000)

    # ── 最终汇总 ──
    print(f"\n\n{'='*70}")
    print("最终汇总")
    print(f"{'='*70}")
    print(f"{'N':>6} | {'经典SA能量':>14} | {'经典SA时间':>12} | {'V6能量':>14} | {'V6时间':>12} | {'能量差%':>8}")
    print("-" * 80)
    for r in results:
        v6_e_str = f"{r['v6_energy']:.2f}" if not np.isnan(r['v6_energy']) else "已跳过"
        v6_t_str = f"{r['v6_time']:.1f}s" if not np.isnan(r['v6_time']) else "-"
        gap_str = ""
        if not np.isnan(r['v6_energy']):
            gap = r['v6_energy'] - r['cls_energy']
            gap_pct = abs(gap) / (abs(r['cls_energy']) + 1e-12) * 100
            gap_str = f"{gap_pct:.1f}%"
        print(f"{r['N']:>6} | {r['cls_energy']:>14.2f} | {r['cls_time']:>10.1f}s | {v6_e_str:>14} | {v6_t_str:>12} | {gap_str:>8}")
