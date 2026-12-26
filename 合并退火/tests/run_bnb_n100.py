"""
N=100 分支定界 单独跑（无时间限制）
同一随机实例 (seed=42, density=0.15)
所有输出写日志: D:\玻色\合并退火\tests\bnb_n100_log.txt
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\experiments')

import numpy as np

LOG = r'D:\玻色\合并退火\tests\bnb_n100_log.txt'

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

def qubo_energy(bits, h, J):
    """bits in {0,1}"""
    return float(bits @ J @ bits + h @ bits)

class Tee:
    """同时写stdout和文件"""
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

    print(f"\n=== N=100 分支定界 启动（无时间限制） ===")
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]")

    h, J = generate_problem(100, density=0.15, seed=42)
    print(f"问题生成完成: N=100, density=0.15, seed=42")

    # 转换 QUBO → Ising（solve_bnb 用 s in {-1,+1}，能量 0.5*s^T J s + h*s）
    # 对应 QUBO 的 x^T J x + h x：J_I = J/2，h_I = rowsum(J)/2 + h/2
    J_ising = J / 2.0
    h_ising = np.sum(J, axis=1) / 2.0 + h / 2.0

    from branch_and_bound import solve_bnb

    t0 = time.time()
    # solve_bnb 返回 4 个值: (best_s, best_energy, nodes_explored, elapsed)
    best_s, best_e_ising, nodes, bnb_elapsed = solve_bnb(J_ising, h_ising, verbose=True)
    elapsed = time.time() - t0

    print(f"\n分支定界完成，耗时: {elapsed:.1f} 秒")
    print(f"探索节点数: {nodes}")
    print(f"最优能量(Ising): {best_e_ising:.4f}")
    print(f"最优解 s (in {{-1,+1}}): {best_s}")

    # 转回 QUBO 能量
    x = (best_s + 1) // 2
    e_qubo = qubo_energy(x, h, J)
    print(f"最优能量(QUBO): {e_qubo:.4f}")
    print("=== 完成 ===")

    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    tee.file.close()
