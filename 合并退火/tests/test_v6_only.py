"""单独测试V6 (max_qubits=20) on N=1000"""
import time, sys
import numpy as np

sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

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
    print(f"生成 N={N} 随机Ising模型...")
    h, J = generate_ising(N, density=0.1, seed=42)

    print(f"\n开始 V6 (max_qubits=20)...")
    t0 = time.time()
    bits, e, res = solve_with_sa_v6(
        h, J, verbose=True,
        max_qubits=20,
        global_coord=True,
        boost_alpha=1.0,
        base_seed=42,
    )
    t = time.time() - t0
    print(f"\n{'='*60}")
    print(f"V6 完成!")
    print(f"  能量: {e:.4f}")
    print(f"  时间: {t:.2f}s")
    print(f"  轮数: {len(res.round_records)}")
    print(f"  每轮时间: {[r.time_s for r in res.round_records]}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
