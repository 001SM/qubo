"""
N=100 BNB v2: 修正下界 + 特征值加速 + SA初始上界
同一随机实例 (seed=42, density=0.15)
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\experiments')

import numpy as np

LOG = r'D:\玻色\合并退火\tests\bnb_v2_n100_log.txt'

def generate_problem(N, density=0.15, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                J[i, j] = np.random.randn()
    J = J + J.T
    np.fill_diagonal(J, 0)
    h = np.random.randn(N) * 0.4
    return h, J

def qubo_energy(bits, h, J):
    return float(bits @ J @ bits + h @ bits)

class Tee:
    def __init__(self, fname):
        self.file = open(fname, 'w', encoding='utf-8')
        self.console = sys.stdout
    def write(self, msg):
        self.console.write(msg)
        self.file.write(msg)
        self.file.flush()
    def flush(self):
        self.console.flush()
        self.file.flush()

if __name__ == '__main__':
    tee = Tee(LOG)
    sys.stdout = tee
    sys.stderr = tee

    print(f"\n=== N=100 BNB v2 ===")
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]")

    h, J = generate_problem(100, density=0.15, seed=42)
    print(f"问题生成: N=100, density=0.15, seed=42")

    # QUBO -> Ising
    J_ising = J / 4.0
    h_ising = np.sum(J, axis=1) / 4.0 + h / 2.0

    # 先跑 SA 获取初始上界
    print("\n--- 运行 SA 获取初始上界 ---")
    sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
    try:
        from sa_iterative_v4 import solve_with_sa_v4
        sa_result = solve_with_sa_v4(J, h, n_reads=1000, verbose=True)
        sa_bits = sa_result.get('bits', sa_result.get('best_x'))
        if sa_bits is not None:
            sa_bits = np.array(sa_bits)
            sa_s = 2 * sa_bits - 1  # QUBO bits -> Ising spins
            print(f"SA 完成, QUBO energy = {qubo_energy(sa_bits, h, J):.4f}")
        else:
            sa_s = None
            print("SA 未返回有效解, 使用贪心初始上界")
    except Exception as e:
        print(f"SA 运行失败: {e}, 使用贪心初始上界")
        sa_s = None

    # 运行 BNB v2
    print("\n--- 运行 BNB v2 ---")
    from bnb_v2 import solve_bnb_v2

    t0 = time.time()
    best_s, best_e_ising, nodes, bnb_elapsed, timed_out = solve_bnb_v2(
        J_ising, h_ising, 
        time_limit=7200,  # 2小时
        init_s=sa_s,
        verbose=True
    )
    elapsed = time.time() - t0

    status = "超时" if timed_out else "完成"
    print(f"\n=== BNB v2 {status} ===")
    print(f"耗时: {elapsed:.1f}s")
    print(f"节点数: {nodes}")
    print(f"最优能量(Ising): {best_e_ising:.6f}")

    # 转回 QUBO
    x = (best_s + 1) // 2
    e_qubo = qubo_energy(x, h, J)
    print(f"最优能量(QUBO): {e_qubo:.6f}")

    # 与 SA 对比
    if sa_s is not None:
        sa_qubo = qubo_energy(sa_bits, h, J)
        print(f"SA QUBO energy: {sa_qubo:.6f}")
        print(f"BNB 改进: {sa_qubo - e_qubo:.6f}")

    print("=== 完成 ===")

    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    tee.file.close()
