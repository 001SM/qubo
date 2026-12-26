"""
V6MP N=1000 测试
n_repeats=100, sub_sa_runs=600, merge_sa_steps=100, 6进程并行
结果写到 D:\玻色\合并退火\tests\v6mp_n1000_result.txt
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

import numpy as np
from sa_iterative_v6mp import solve_with_sa_v6mp

LOG_FILE = r'D:\玻色\合并退火\tests\v6mp_n1000_result.txt'

def log(msg):
    ts = time.strftime('%H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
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


if __name__ == "__main__":
    # 清空旧日志
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        f.write(f"=== V6MP N=1000 测试 启动于 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write("参数: n_repeats=100, sub_sa_runs=600, merge_sa_steps=100, 6进程并行\n\n")

    N = 1000
    log(f"生成问题: N={N}, density=0.15, seed=42")
    h, J = generate_problem(N, density=0.15, seed=42)
    log(f"问题生成完成")

    log(f"启动 V6MP...")
    t0 = time.time()

    bits, energy, result = solve_with_sa_v6mp(
        h, J, verbose=True,
        max_qubits=20,
        n_repeats=100,
        sub_sa_runs=600,
        sub_sa_steps=80,
        merge_sa_steps=100,
        n_workers=6,
    )

    total_time = time.time() - t0
    rounds = len(result.round_records) if hasattr(result, 'round_records') else '?'

    log(f"\n==== V6MP N=1000 完成 ====")
    log(f"最优能量: {energy:.4f}")
    log(f"总轮数:   {rounds}")
    log(f"总耗时:   {total_time:.2f}s ({total_time/60:.1f}min)")
