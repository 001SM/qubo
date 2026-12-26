"""
V4 (vote_rounds=20) vs V6 (max_qubits=20) 对比测试
N=1000 随机Ising模型
"""
import time, sys
import numpy as np

sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

from sa_iterative_v4 import solve_with_sa_v4
from sa_iterative_v6 import solve_with_sa_v6


def generate_ising(N, density=0.1, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn() * 2.0
    J = J + J.T
    h = np.random.randn(N) * 0.3
    return h, J


def main():
    N = 1000
    print(f"\n{'='*60}")
    print(f"V4 (vote_rounds=20) vs V6 (max_qubits=20)")
    print(f"N={N} 随机Ising模型")
    print(f"{'='*60}")

    h, J = generate_ising(N, density=0.1, seed=42)

    results = {}

    # V4
    print(f"\n{'='*60}")
    print(f"V4 (vote_rounds=20)")
    print(f"{'='*60}")
    t0 = time.time()
    bits4, e4, res4 = solve_with_sa_v4(
        h, J, verbose=True,
        vote_rounds=20,
        boost_alpha=1.0,
        base_seed=42,
    )
    t4 = time.time() - t0
    print(f"\nV4: energy={e4:.4f}, time={t4:.2f}s, rounds={len(res4.round_records)}")
    results['V4'] = (e4, t4, len(res4.round_records))

    # V6
    print(f"\n{'='*60}")
    print(f"V6 (max_qubits=20, n_repeats=10)")
    print(f"{'='*60}")
    t0 = time.time()
    bits6, e6, res6 = solve_with_sa_v6(
        h, J, verbose=True,
        max_qubits=20,
        n_repeats=10,
        sa_runs_per_group=1,
        base_seed=42,
    )
    t6 = time.time() - t0
    print(f"\nV6: energy={e6:.4f}, time={t6:.2f}s, rounds={len(res6.round_records)}")
    results['V6'] = (e6, t6, len(res6.round_records))

    # 汇总
    print(f"\n{'='*60}")
    print(f"汇总 (N={N})")
    print(f"{'='*60}")
    print(f"{'方法':<10} {'能量':>12} {'时间(s)':>10} {'轮数':>6}")
    print(f"{'-'*60}")
    for name, (e, t, r) in results.items():
        print(f"{name:<10} {e:>12.4f} {t:>10.2f} {r:>6}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
