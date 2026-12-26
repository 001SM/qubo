"""经典SA并行版：多进程跑多组配置，充分退火"""
import sys, os, time, multiprocessing, itertools
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END

def gen(N, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.15:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4
    return h, J

def _sa_worker(args):
    """单组SA配置，供多进程调用"""
    linear, quad_pkl, cfg = args
    import numpy as np
    from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END
    import pickle, base64
    
    # quad_pkl 是 base64 encoded pickle（避免 Windows 多进程 numpy 数组问题）
    quad_bytes = base64.b64decode(quad_pkl)
    quadratic = pickle.loads(quad_bytes)
    nb = _make_neighbor_list(quadratic)
    
    bits, e = _run_sa_single(
        linear, nb,
        cfg['T_start'], cfg['T_end'], cfg['steps'],
        seed=cfg['seed'],
        init_mode=cfg['init_mode'],
        cooling_type=cfg['cooling_type'],
        reheat_interval=cfg['reheat_interval'],
    )
    return bits.copy(), float(e)

def classical_sa_parallel(linear, quadratic, n_workers=None, verbose=True):
    """
    经典SA多进程并行版。
    n_workers：进程数，默认CPU核心数。
    """
    N = len(linear)
    if n_workers is None:
        n_workers = min(multiprocessing.cpu_count(), 8)
    
    # 生成配置
    step_cfgs = [N * 200]
    if N <= 500:
        step_cfgs.append(N * 500)
    
    configs = []
    for steps in step_cfgs:
        for init_mode in range(5):
            for cooling in range(3):
                reheat = steps // 3 if (cooling == 2) else 0
                seed = 42 + init_mode * 97 + cooling * 31 + steps % 999
                ts = SA_T_START * (0.8 + 0.4 * ((init_mode * 13) % 10) / 10.0)
                ts = max(ts, SA_T_END * 10)
                configs.append({
                    'steps': steps, 'init_mode': init_mode,
                    'cooling_type': cooling, 'reheat_interval': reheat,
                    'seed': seed, 'T_start': ts, 'T_end': SA_T_END,
                })
    
    # 加几组随机T
    for i in range(5):
        configs.append({
            'steps': N * 200, 'init_mode': i % 5,
            'cooling_type': i % 3, 'reheat_interval': 0,
            'seed': 42 + i * 7919,
            'T_start': SA_T_START * (0.5 + i * 0.3),
            'T_end': SA_T_END,
        })
    
    if verbose:
        sys.stderr.write(f"经典SA并行: {len(configs)}组配置, {n_workers}进程, N={N}\n")
        sys.stderr.flush()
    
    # pickle quadratic（跨进程传递）
    import pickle, base64
    quad_bytes = pickle.dumps(quadratic)
    quad_pkl = base64.b64encode(quad_bytes).decode()
    
    linear_copy = linear.copy()
    
    args_list = [(linear_copy, quad_pkl, cfg) for cfg in configs]
    
    best_bits = None
    best_energy = float('inf')
    t0 = time.time()
    
    # 多进程池
    with multiprocessing.Pool(processes=n_workers) as pool:
        results = pool.map(_sa_worker, args_list)
    
    for bits, e in results:
        if e < best_energy:
            best_energy = e
            best_bits = bits.copy()
    
    total_time = time.time() - t0
    if verbose:
        sys.stderr.write(f"完成: 最优能量={best_energy:.4f}  耗时={total_time:.2f}s\n")
        sys.stderr.flush()
    
    return best_bits, best_energy, total_time

def main():
    sys.stderr.write("="*60 + "\n")
    sys.stderr.write("经典SA并行版\n")
    sys.stderr.write("="*60 + "\n")
    sys.stderr.flush()
    
    # N=200
    sys.stderr.write("\n【N=200】生成问题...\n")
    sys.stderr.flush()
    h200, J200 = gen(200, 42)
    sys.stderr.write("开始经典SA...\n")
    sys.stderr.flush()
    _, e200, t200 = classical_sa_parallel(h200, J200, n_workers=4, verbose=True)
    
    # N=2000
    sys.stderr.write("\n【N=2000】生成问题...\n")
    sys.stderr.flush()
    h2k, J2k = gen(2000, 42)
    sys.stderr.write("开始经典SA...\n")
    sys.stderr.flush()
    _, e2k, t2k = classical_sa_parallel(h2k, J2k, n_workers=4, verbose=True)
    
    # 汇总
    sys.stderr.write("\n" + "="*60 + "\n")
    sys.stderr.write("汇总\n")
    sys.stderr.write("="*60 + "\n")
    sys.stderr.write(f"N=200:   能量={e200:.4f}  时间={t200:.2f}s\n")
    sys.stderr.write(f"N=2000:  能量={e2k:.4f}  时间={t2k:.2f}s\n")
    sys.stderr.flush()
    
    # 保存
    with open(r"D:\玻色\合并退火\tests\cls_parallel_result.txt", "w") as f:
        f.write(f"N=200: energy={e200:.4f} time={t200:.2f}s\n")
        f.write(f"N=2000: energy={e2k:.4f} time={t2k:.2f}s\n")
    
    # V6 N=200 已知结果
    sys.stderr.write(f"\nV6 N=200 (sub_sa_runs=500): -302.2252 (11509s)\n")
    sys.stderr.write(f"V6 优于经典SA N=200: {(-302.2252 < e200)}\n")
    sys.stderr.flush()

if __name__ == "__main__":
    # Windows多进程必须加这个
    multiprocessing.freeze_support()
    main()
