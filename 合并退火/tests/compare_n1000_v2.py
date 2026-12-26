"""
复杂QUBO N=1000: 经典SA vs V6MP 对比实验 v2 (修复版)
- 问题: density=0.25, 混合符号J, 团簇效应, 外部场bias
- 经典SA: 10组配置, max_steps=200000, 预计 ~18min
- V6MP: 6进程, n_repeats=20, sub_sa_runs=200, 预计 ~40-60min
- 顺序执行: 先经典SA, 后V6MP
"""
import sys, os, time, traceback
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')

import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END
from sa_iterative_v6mp import solve_with_sa_v6mp

CLS_LOG = r'D:\玻色\合并退火\tests\cls_n1000_v2_result.txt'
V6MP_LOG = r'D:\玻色\合并退火\tests\v6mp_n1000_v2_result.txt'
COMPARE_LOG = r'D:\玻色\合并退火\tests\compare_n1000_v2_summary.txt'
ERR_LOG = r'D:\玻色\合并退火\tests\compare_n1000_v2_err.txt'
N = 1000
SEED = 99

def log(filepath, msg):
    ts = time.strftime('%H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(line + '\n')
        f.flush()
        os.fsync(f.fileno())

def log_err(msg):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(ERR_LOG, 'a', encoding='utf-8') as f:
        f.write(f"[{ts}] {msg}\n")
        f.flush()
        os.fsync(f.fileno())

def generate_complex_qubo(N, density=0.25, seed=99):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < density:
                w = np.random.randn() * (1.0 + 0.5 * np.random.random())
                J[i, j] = w
    J = J + J.T
    n_clusters = 5
    for _ in range(n_clusters):
        center = np.random.randint(0, N)
        cs = np.random.randint(10, 50)
        lo, hi = max(0, center - cs//2), min(N, center + cs//2)
        for i in range(lo, hi):
            for j in range(i+1, hi):
                if J[i, j] != 0:
                    J[i, j] *= np.random.uniform(1.5, 3.0)
                    J[j, i] = J[i, j]
    h = np.random.randn(N) * 0.5
    return h, J

def main():
    t_start = time.time()

    with open(COMPARE_LOG, 'w', encoding='utf-8') as f:
        f.write(f"=== N=1000 复杂QUBO 经典SA vs V6MP 对比 ===\n")
        f.write(f"启动时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"参数: N={N}, density=0.25, seed={SEED}, 团簇=5\n\n")

    print(f"[{time.strftime('%H:%M:%S')}] 生成复杂QUBO: N={N}, density=0.25, seed={SEED}")
    h, J = generate_complex_qubo(N, density=0.25, seed=SEED)
    nnz = np.count_nonzero(J)
    print(f"[{time.strftime('%H:%M:%S')}] 问题规模: {nnz} 非零边, 密度={nnz/(N*N):.4f}")

    # ====== 阶段1: 经典SA ======
    with open(CLS_LOG, 'w', encoding='utf-8') as f:
        f.write(f"=== 经典SA N={N} (v2 复杂QUBO) 启动于 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

    print(f"\n{'='*50}")
    print(f"阶段1: 经典SA (10组配置)")
    print(f"{'='*50}")

    nb = _make_neighbor_list(J)
    steps = N * 200
    configs = []
    for init_mode in [0, 1, 3]:
        for cooling in [0, 1, 2]:
            configs.append({
                'max_steps': steps, 'init_mode': init_mode,
                'cooling_type': cooling, 'reheat_interval': 0,
                'seed': SEED + init_mode * 97 + cooling * 31,
                'T_start': SA_T_START, 'T_end': SA_T_END,
            })
    configs.append({
        'max_steps': steps, 'init_mode': 2, 'cooling_type': 0,
        'reheat_interval': max(1000, N * 5), 'seed': 9999,
        'T_start': SA_T_START, 'T_end': SA_T_END,
    })

    log(CLS_LOG, f"经典SA: {len(configs)} 组, max_steps={steps}, 1线程")
    cls_best_e = float('inf')
    t0 = time.time()

    for i, cfg in enumerate(configs):
        try:
            bits, e = _run_sa_single(linear=h, neighbor_list=nb, **cfg)
            if e < cls_best_e:
                cls_best_e = e
            elapsed = time.time() - t0
            log(CLS_LOG, f"  [{i+1}/{len(configs)}] best={cls_best_e:.4f}  {elapsed:.1f}s")
        except Exception as inner_e:
            log(CLS_LOG, f"  [{i+1}/{len(configs)}] FAIL: {inner_e}")
            log_err(f"SA config [{i+1}/{len(configs)}] crashed: {inner_e}\n{traceback.format_exc()}")

    cls_time = time.time() - t0
    log(CLS_LOG, f"\n完成! energy={cls_best_e:.4f}  time={cls_time:.1f}s ({cls_time/60:.1f}min)")
    print(f"  经典SA完成: energy={cls_best_e:.4f}  {cls_time:.1f}s")

    # ====== 阶段2: V6MP ======
    with open(V6MP_LOG, 'w', encoding='utf-8') as f:
        f.write(f"=== V6MP N={N} (v2 复杂QUBO) 启动于 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write("参数: n_repeats=20, sub_sa_runs=200, merge_sa_steps=100, 6进程\n\n")

    print(f"\n{'='*50}")
    print(f"阶段2: V6MP (6进程并行)")
    print(f"{'='*50}")

    log(V6MP_LOG, f"启动 V6MP...")
    t0 = time.time()
    bits, v6mp_e, result = solve_with_sa_v6mp(
        h, J, verbose=True,
        max_qubits=20, n_repeats=20,
        sub_sa_runs=200, sub_sa_steps=80,
        merge_sa_steps=100, n_workers=6,
    )
    v6mp_time = time.time() - t0
    rounds = len(result.round_records) if hasattr(result, 'round_records') else '?'
    log(V6MP_LOG, f"\n完成! energy={v6mp_e:.4f}  rounds={rounds}  time={v6mp_time:.1f}s ({v6mp_time/60:.1f}min)")
    print(f"  V6MP完成: energy={v6mp_e:.4f}  {v6mp_time:.1f}s")

    # ====== 汇总 ======
    print(f"\n{'='*50}")
    print(f"对比结果 (N={N}, density=0.25, seed={SEED}):")
    print(f"  经典SA: {cls_best_e:.4f}  {cls_time:.1f}s ({cls_time/60:.1f}min)")
    print(f"  V6MP:   {v6mp_e:.4f}  {v6mp_time:.1f}s ({v6mp_time/60:.1f}min)")
    gap = v6mp_e - cls_best_e
    improvement = abs(gap / cls_best_e) * 100
    print(f"  能量差: {gap:.4f} ({improvement:.2f}%  {'更优' if gap < 0 else '更差'})")

    total_time = time.time() - t_start
    with open(COMPARE_LOG, 'a', encoding='utf-8') as f:
        f.write(f"完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总耗时: {total_time:.1f}s ({total_time/60:.1f}min)\n")
        f.write(f"经典SA: energy={cls_best_e:.4f}  time={cls_time:.1f}s ({cls_time/60:.1f}min)\n")
        f.write(f"V6MP: energy={v6mp_e:.4f}  time={v6mp_time:.1f}s ({v6mp_time/60:.1f}min)\n")
        f.write(f"能量差: {gap:.4f} ({improvement:.2f}% {'更优' if gap < 0 else '更差'})\n")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.format_exc()
        log_err(f"CRASH: {e}\n{tb}")
        print(f"FATAL: {e}", flush=True)
        with open(COMPARE_LOG, 'a', encoding='utf-8') as f:
            f.write(f"\n[CRASH] {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{e}\n{tb}\n")
