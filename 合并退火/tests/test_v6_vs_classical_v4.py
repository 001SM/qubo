"""
V6 vs 经典SA对比测试（v4 - 精简快速版）
=======================
经典SA：每规模只跑12组配置，步数适中，立即输出。
V6 N=2000：sub_sa_runs=50。
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END
from sa_iterative_v6 import solve_with_sa_v6

def log(msg):
    """立即输出（不缓冲）"""
    print(msg, flush=True)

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


def classical_sa_fast(linear, quadratic, verbose=True):
    """
    经典SA：精简多组条件，快速运行。
    共12组配置，步数=N*200（N<=500时加N*500）。
    """
    N = len(linear)
    nb = _make_neighbor_list(quadratic)

    configs = []
    # 步数配置
    step_cfgs = [N * 200]
    if N <= 500:
        step_cfgs.append(N * 500)

    for steps in step_cfgs:
        for init_mode in [0, 1, 3]:      # 随机、全0、贪心
            for cooling in [0, 2]:         # 指数、S型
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
        'steps': N * 200,
        'init_mode': 0,
        'cooling_type': 0,
        'reheat_interval': max(1000, N * 5),
        'seed': 9999,
        'T_start': SA_T_START,
        'T_end': SA_T_END,
    })

    if verbose:
        log(f"  经典SA: {len(configs)} 组配置, N={N}, 步数={[c['steps'] for c in configs[:3]]}...")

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
        if verbose and (i + 1) % 3 == 0:
            elapsed = time.time() - t0
            log(f"    进度: {i+1}/{len(configs)}  当前最优: {best_energy:.2f}  耗时: {elapsed:.1f}s")

    total_time = time.time() - t0
    if verbose:
        log(f"  经典SA完成: 最优能量={best_energy:.4f}  耗时={total_time:.2f}s")
    return best_bits, best_energy, total_time


def run_classical_only(N, seed=42):
    """只跑经典SA，返回能量和时间"""
    log(f"\n{'#'*70}")
    log(f"# N = {N}  经典SA充分退火")
    log(f"{'#'*70}")

    h, J = generate_problem(N, density=0.15, seed=seed)
    log(f"  问题生成完成: {N} 变量, 密度 0.15")

    log(f"\n{'='*50}")
    log(f"经典SA（全图充分退火）")
    log(f"{'='*50}")
    cls_bits, cls_energy, cls_time = classical_sa_fast(h, J, verbose=True)

    log(f"\n  经典SA结果: 能量={cls_energy:.4f}  时间={cls_time:.2f}s")
    return cls_energy, cls_time


def run_v6_only(N, sub_sa_runs, seed=42):
    """只跑V6，返回能量、时间、轮数"""
    log(f"\n{'#'*70}")
    log(f"# N = {N}  V6 (sub_sa_runs={sub_sa_runs})")
    log(f"{'#'*70}")

    h, J = generate_problem(N, density=0.15, seed=seed)

    log(f"\n{'='*50}")
    log(f"V6（分区+合并图, sub_sa_runs={sub_sa_runs}, 阈值=0.80）")
    log(f"{'='*50}")
    t0 = time.time()
    v6_bits, v6_energy, v6_res = solve_with_sa_v6(
        h, J, verbose=True,
        max_qubits=20,
        n_repeats=15,
        sub_sa_runs=sub_sa_runs,
        sub_sa_steps=80,
        merge_sa_steps=300,
        consensus_threshold=0.80,
        confidence_offset=0.12,
    )
    v6_time = time.time() - t0
    v6_rounds = len(v6_res.round_records)

    log(f"\n  V6结果: 能量={v6_energy:.4f}  时间={v6_time:.2f}s  轮数={v6_rounds}")
    return v6_energy, v6_time, v6_rounds


if __name__ == "__main__":
    log("=" * 70)
    log("V6 vs 经典SA对比测试")
    log("=" * 70)

    results = []

    # ── N=200 ──
    # 已知：V6 sub_sa_runs=500 结果 -302.23 (11509s, 14轮)
    log("\n\n【阶段1】N=200 经典SA（V6结果已知，跳过V6）")
    cls200_e, cls200_t = run_classical_only(200, seed=42)
    v6_200_e = -302.2252
    v6_200_t = 11509.49
    v6_200_r = 14
    gap200 = v6_200_e - cls200_e
    gap200_pct = abs(gap200) / (abs(cls200_e) + 1e-12) * 100
    winner200 = "V6" if v6_200_e < cls200_e else "经典SA"
    results.append({
        'N': 200, 'v6_runs': 500,
        'cls_e': cls200_e, 'cls_t': cls200_t,
        'v6_e': v6_200_e, 'v6_t': v6_200_t, 'v6_r': v6_200_r,
        'gap_pct': gap200_pct, 'winner': winner200,
    })
    log(f"\n  N=200 对比: 经典SA={cls200_e:.4f} vs V6={v6_200_e:.4f}  V6更优={v6_200_e < cls200_e}")

    # ── N=2000 经典SA ──
    log("\n\n【阶段2】N=2000 经典SA")
    cls2000_e, cls2000_t = run_classical_only(2000, seed=42)

    # ── N=2000 V6（sub_sa_runs=50）──
    log("\n\n【阶段3】N=2000 V6 (sub_sa_runs=50)")
    v6_2000_e, v6_2000_t, v6_2000_r = run_v6_only(2000, sub_sa_runs=50, seed=42)
    gap2000 = v6_2000_e - cls2000_e
    gap2000_pct = abs(gap2000) / (abs(cls2000_e) + 1e-12) * 100
    winner2000 = "V6" if v6_2000_e < cls2000_e else "经典SA"
    results.append({
        'N': 2000, 'v6_runs': 50,
        'cls_e': cls2000_e, 'cls_t': cls2000_t,
        'v6_e': v6_2000_e, 'v6_t': v6_2000_t, 'v6_r': v6_2000_r,
        'gap_pct': gap2000_pct, 'winner': winner2000,
    })

    # ── 最终汇总 ──
    log(f"\n\n{'='*70}")
    log("最终汇总")
    log(f"{'='*70}")
    hdr = f"{'N':>6} | {'V6runs':>6} | {'经典SA能量':>14} | {'经典SA时间':>12} | {'V6能量':>14} | {'V6时间':>12} | {'能量差%':>8} | {'胜者':>8}"
    log(hdr)
    log("-" * len(hdr))
    for r in results:
        log(f"{r['N']:>6} | {r['v6_runs']:>6} | {r['cls_e']:>14.2f} | {r['cls_t']:>10.1f}s | {r['v6_e']:>14.2f} | {r['v6_t']:>10.1f}s | {r['gap_pct']:>7.1f}% | {r['winner']:>8}")
