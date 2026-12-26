"""
经典SA N=1000 充分退火测试
结果写到 D:\玻色\合并退火\tests\cls_n1000_result.txt
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END

LOG_FILE = r'D:\玻色\合并退火\tests\cls_n1000_result.txt'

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

def classical_sa_full(linear, quadratic, N):
    nb = _make_neighbor_list(quadratic)
    configs = []
    # N=1000: 步数=N*200（充分退火）
    step_cfgs = [N * 200]
    for steps in step_cfgs:
        for init_mode in [0, 1, 3]:      # 随机、全0、贪心
            for cooling in [0, 2]:        # 指数、S型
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

    log(f"经典SA: {len(configs)} 组配置, 步数={N*200}")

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
        elapsed = time.time() - t0
        log(f"  进度: {i+1}/{len(configs)}  当前最优: {best_energy:.4f}  耗时: {elapsed:.1f}s")

    total_time = time.time() - t0
    log(f"\n==== 经典SA N=1000 完成 ====")
    log(f"最优能量: {best_energy:.4f}")
    log(f"总耗时:   {total_time:.2f}s ({total_time/60:.1f}min)")
    return best_energy, total_time


if __name__ == "__main__":
    # 清空旧日志
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        f.write(f"=== 经典SA N=1000 测试 启动于 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

    N = 1000
    log(f"生成问题: N={N}, density=0.15, seed=42")
    h, J = generate_problem(N, density=0.15, seed=42)
    log(f"问题生成完成")

    energy, t = classical_sa_full(h, J, N)
    log(f"\n最终结果: energy={energy:.4f}  time={t:.1f}s")
