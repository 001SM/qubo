"""
N=100 V6MP 单独跑
同一随机实例 (seed=42, density=0.15)
所有输出写日志: D:\玻色\合并退火\tests\v6mp_n100_log.txt
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

import numpy as np

LOG = r'D:\玻色\合并退火\tests\v6mp_n100_log.txt'

def log(msg):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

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
    return float(bits @ J @ bits + h @ bits)

class Tee:
    """同时写stdout和文件"""
    def __init__(self, fname):
        self.file = open(fname, 'a', encoding='utf-8')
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

    print(f"\n=== N=100 V6MP 启动 ===")
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 问题: N=100, density=0.15, seed=42")

    h, J = generate_problem(100, density=0.15, seed=42)
    print(f"问题生成完成")

    from sa_iterative_v6mp import solve_with_sa_v6mp

    print(f"问题: h shape={h.shape}, J shape={J.shape}")

    t0 = time.time()
    bits, energy, result = solve_with_sa_v6mp(h, J, verbose=True)
    elapsed = time.time() - t0

    e = qubo_energy(bits, h, J)
    rounds = len(result.round_records) if hasattr(result, 'round_records') else '?'
    print(f"\nV6MP完成，耗时: {elapsed:.1f} 秒")
    print(f"最优能量(QUBO): {e:.4f}")
    print(f"总轮数: {rounds}")
    print("=== 完成 ===")

    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    tee.file.close()
