"""
V4 vs V5(max_iter=20) vs V6(max_qubits=20) 对比测试
N=1000 随机Ising模型
"""
import time, sys, os
import numpy as np

sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

from sa_iterative_v4 import sa_iterative_v4, solve_with_sa_v4
from sa_iterative_v5 import sa_iterative_v5, solve_with_sa_v5
from sa_iterative_v6 import sa_iterative_v6, solve_with_sa_v6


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


def run_v4(h, J, seed=42):
    np.random.seed(seed)
    t0 = time.time()
    bits, e, res = solve_with_sa_v4(
        h, J, verbose=True,
        vote_rounds=20,  # 固定20次SA
        boost_alpha=1.0,
        base_seed=seed,
    )
    t = time.time() - t0
    return bits, e, res, t


def run_v5(h, J, seed=42):
    np.random.seed(seed)
    t0 = time.time()
    bits, e, res = solve_with_sa_v5(
        h, J, verbose=True,
        max_iter=20,       # 20轮迭代
        conf_thresh_init=0.92,  # 降低门槛，加速
        vote_rounds=20,    # 固定20次SA
        boost_alpha=1.0,
        base_seed=seed,
    )
    t = time.time() - t0
    return bits, e, res, t


def run_v6(h, J, seed=42):
    np.random.seed(seed)
    t0 = time.time()
    bits, e, res = solve_with_sa_v6(
        h, J, verbose=True,
        max_qubits=20,     # 每组最多20个变量
        global_coord=True,
        vote_rounds=None,   # 动态计算
        boost_alpha=1.0,
        base_seed=seed,
    )
    t = time.time() - t0
    return bits, e, res, t


def main():
    N = 1000
    print(f"\n{'#'*60}")
    print(f"# V4 vs V5(20轮) vs V6(20qubits) 对比测试")
    print(f"# N={N} 随机Ising模型")
    print(f"{'#'*60}")

    h, J = generate_ising(N, density=0.1, seed=42)

    # 参考解：多次SA取最好
    print(f"\n{'='*60}")
    print(f"计算参考解（5次SA取最好）...")
    print(f"{'='*60}")
    best_e = float('inf')
    best_bits = None
    for run_i in range(5):
        # 简单SA
        bits_i, e_i = sa_single(h, J, seed=42+run_i*7)
        if e_i < best_e:
            best_e = e_i
            best_bits = bits_i.copy()
    print(f"参考解能量: {best_e:.4f}")

    results = {}

    # V4
    print(f"\n{'='*60}")
    print(f"V4 (vote_rounds=20)")
    print(f"{'='*60}")
    bits4, e4, res4, t4 = run_v4(h, J, seed=42)
    gap4 = (e4 - best_e) / abs(best_e) * 100
    print(f"\nV4 结果: energy={e4:.4f}, gap={gap4:.2f}%, time={t4:.2f}s, rounds={len(res4.round_records)}")
    results['V4'] = (e4, gap4, t4, len(res4.round_records))

    # V5
    print(f"\n{'='*60}")
    print(f"V5 (max_iter=20, conf>=0.92)")
    print(f"{'='*60}")
    bits5, e5, res5, t5 = run_v5(h, J, seed=42)
    gap5 = (e5 - best_e) / abs(best_e) * 100
    print(f"\nV5 结果: energy={e5:.4f}, gap={gap5:.2f}%, time={t5:.2f}s, rounds={len(res5.round_records)}")
    results['V5'] = (e5, gap5, t5, len(res5.round_records))

    # V6
    print(f"\n{'='*60}")
    print(f"V6 (max_qubits=20, 随机分割)")
    print(f"{'='*60}")
    bits6, e6, res6, t6 = run_v6(h, J, seed=42)
    gap6 = (e6 - best_e) / abs(best_e) * 100
    print(f"\nV6 结果: energy={e6:.4f}, gap={gap6:.2f}%, time={t6:.2f}s, rounds={len(res6.round_records)}")
    results['V6'] = (e6, gap6, t6, len(res6.round_records))

    # 汇总
    print(f"\n{'='*60}")
    print(f"汇总对比 (N={N})")
    print(f"{'='*60}")
    print(f"{'方法':<10} {'能量':>12} {'差距%':>8} {'时间(s)':>10} {'轮数':>6}")
    print(f"{'-'*60}")
    for name, (e, gap, t, r) in results.items():
        print(f"{name:<10} {e:>12.4f} {gap:>7.2f}% {t:>10.2f} {r:>6}")
    print(f"{'='*60}")
    print(f"参考解能量: {best_e:.4f}")
    print(f"{'='*60}")


def sa_single(h, J, T_start=5.0, T_end=0.001, max_steps=None, seed=42):
    """单次SA运行"""
    N = len(h)
    if max_steps is None:
        max_steps = N * 150
    rng = np.random.RandomState(seed)
    bits = rng.randint(0, 2, N).astype(np.int8)
    energy = float(bits @ J @ bits + h @ bits)
    best_bits = bits.copy()
    best_energy = energy
    T = T_start
    alpha = (T_end / T_start) ** (1.0 / max_steps)
    for step in range(max_steps):
        idx = rng.randint(0, N)
        bits_new = bits.copy()
        bits_new[idx] = 1 - bits_new[idx]
        delta = h[idx] * (2*bits_new[idx] - 1)
        for j in range(N):
            if j != idx:
                delta += J[idx, j] * (2*bits_new[idx] - 1) * (2*bits[j] - 1)
        if delta < 0 or rng.rand() < np.exp(-delta / T):
            bits = bits_new
            energy += delta
            if energy < best_energy:
                best_energy = energy
                best_bits = bits.copy()
        T *= alpha
    return best_bits, best_energy


if __name__ == '__main__':
    main()
