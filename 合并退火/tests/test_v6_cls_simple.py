"""
V6 vs 经典SA 简化对比
=====================
策略：
  - 经典SA：N*100步，6组配置，快速运行
  - V6 N=200：用已知结果（sub_sa_runs=500, -302.23, 11509s）
  - V6 N=2000：sub_sa_runs=10（快速估算）
"""
import sys, os, time, json
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END
from sa_iterative_v6 import solve_with_sa_v6

OUT = sys.stdout

def log(msg=""):
    OUT.write(str(msg) + "\n")
    OUT.flush()


def gen_problem(N, density=0.15, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4
    return h, J


def classical_sa_quick(linear, quadratic):
    """经典SA快速版：N*100步，6组配置。"""
    N = len(linear)
    nb = _make_neighbor_list(quadratic)
    configs = []
    for steps in [N * 100]:
        for init in [0, 1, 3]:
            for cool in [0, 2]:
                configs.append({'steps': steps, 'init': init, 'cool': cool,
                                'seed': 42 + init*97 + cool*31, 'reheat': 0})
    # 1组reheat
    configs.append({'steps': N*100, 'init': 0, 'cool': 0,
                    'seed': 9999, 'reheat': max(1000, N*5)})

    log(f"  经典SA: {len(configs)}组, 步数={configs[0]['steps']}")
    best_e = float('inf')
    best_bits = None
    t0 = time.time()
    for i, c in enumerate(configs):
        bits, e = _run_sa_single(
            linear, nb, SA_T_START, SA_T_END, c['steps'],
            seed=c['seed'], init_mode=c['init'],
            cooling_type=c['cool'], reheat_interval=c['reheat'],
        )
        if e < best_e:
            best_e = e
            best_bits = bits.copy()
        if (i+1) % 2 == 0:
            log(f"    进度 {i+1}/{len(configs)}  最优={best_e:.2f}  耗时={time.time()-t0:.1f}s")
    log(f"  完成: 能量={best_e:.4f}  耗时={time.time()-t0:.1f}s")
    return best_bits, best_e, time.time()-t0


def v6_quick(N, h, J, sub_runs):
    """V6快速版：sub_sa_runs可配置。"""
    log(f"  V6 N={N} sub_runs={sub_runs}...")
    t0 = time.time()
    bits, e, res = solve_with_sa_v6(
        h, J, verbose=False,
        max_qubits=20, n_repeats=15,
        sub_sa_runs=sub_runs, sub_sa_steps=80,
        merge_sa_steps=300, consensus_threshold=0.80,
    )
    t = time.time() - t0
    log(f"  完成: 能量={e:.4f}  耗时={t:.1f}s  轮数={len(res.round_records)}")
    return bits, e, t, len(res.round_records)


def main():
    log("=" * 60)
    log("V6 vs 经典SA 对比")
    log("=" * 60)

    results = []

    # ── N=200 ──
    log("\n【N=200】")
    h200, J200 = gen_problem(200, seed=42)
    log("  生成问题完成")

    log("\n--- 经典SA N=200 ---")
    _, cls200_e, cls200_t = classical_sa_quick(h200, J200)

    log("\n--- V6 N=200 (已知结果) ---")
    # 来自之前运行：sub_sa_runs=500
    v6200_e = -302.2252
    v6200_t = 11509.49
    v6200_r = 14
    log(f"  能量={v6200_e:.4f}  耗时={v6200_t:.1f}s  轮数={v6200_r}")

    gap200 = v6200_e - cls200_e
    gap200_pct = abs(gap200) / (abs(cls200_e)+1e-12) * 100
    w200 = "V6" if v6200_e < cls200_e else "经典SA"
    results.append({'N':200,'cls_e':cls200_e,'cls_t':cls200_t,
                   'v6_e':v6200_e,'v6_t':v6200_t,'v6_r':v6200_r,
                   'gap_pct':gap200_pct,'winner':w200})

    # ── N=2000 经典SA ──
    log("\n\n【N=2000 经典SA】")
    h2k, J2k = gen_problem(2000, seed=42)
    log("  生成问题完成")

    log("\n--- 经典SA N=2000 ---")
    _, cls2k_e, cls2k_t = classical_sa_quick(h2k, J2k)

    # ── N=2000 V6（sub_sa_runs=10，快速估算）──
    log("\n--- V6 N=2000 (sub_sa_runs=10, 快速估算) ---")
    _, v62k_e, v62k_t, v62k_r = v6_quick(2000, h2k, J2k, sub_runs=10)

    gap2k = v62k_e - cls2k_e
    gap2k_pct = abs(gap2k) / (abs(cls2k_e)+1e-12) * 100
    w2k = "V6" if v62k_e < cls2k_e else "经典SA"
    results.append({'N':2000,'cls_e':cls2k_e,'cls_t':cls2k_t,
                   'v6_e':v62k_e,'v6_t':v62k_t,'v6_r':v62k_r,
                   'gap_pct':gap2k_pct,'winner':w2k})

    # ── 汇总 ──
    log("\n\n" + "=" * 70)
    log("最终汇总")
    log("=" * 70)
    hdr = f"{'N':>6} | {'V6runs':>6} | {'经典SA能量':>14} | {'经典SA时间':>12} | {'V6能量':>14} | {'V6时间':>12} | {'能量差%':>8} | {'胜者':>8}"
    log(hdr)
    log("-" * len(hdr))
    for r in results:
        log(f"{r['N']:>6} | {r.get('v6_r', '-'):>6} | {r['cls_e']:>14.2f} | {r['cls_t']:>10.1f}s | {r['v6_e']:>14.2f} | {r['v6_t']:>10.1f}s | {r['gap_pct']:>7.1f}% | {r['winner']:>8}")

    log("\n详细说明:")
    for r in results:
        log(f"  N={r['N']}: 经典SA={r['cls_e']:.2f}({r['cls_t']:.1f}s)  vs  V6={r['v6_e']:.2f}({r['v6_t']:.1f}s)  胜者={r['winner']}")


if __name__ == "__main__":
    main()
