"""测试不同SA参数配置的速度/质量权衡"""
import sys
sys.path.insert(0, r'D:\玻色\合并退火')
from experiment_large_ising import generate_random_ising, simulated_annealing, qubo_energy
import numpy as np
import time
import pickle
import os

# 加载N=1000的实验数据
path = os.path.join(r'D:\中间产物', 'ising_exp_1000vars.pkl')
with open(path, 'rb') as f:
    # Need to import ExperimentResult etc. from the module
    # Actually pickle will handle this if we import from the module
    pass

# 直接用相同seed重新生成Ising问题
n = 1000
density = 0.03
seed = 42
linear, quadratic = generate_random_ising(n, density, seed)
print(f'N={n}, 密度={density}, 边数≈{int(n*(n-1)*density/2)}')

# 原实验结果（从昨天记录）
print(f'原实验SA结果: E=-1562.40, 时间=10.1s')
print(f'原实验QAOA结果: E=-1231.38, 时间=730.8s')
print()

# 测试不同SA参数
configs = [
    ('快(原参数)',     10.0, 0.001,  0.9995,   1,  500000),
    ('中(冷却更慢)',   10.0, 0.001,  0.999,   10,  500000),
    ('慢(充分收敛)',   10.0, 0.0001, 0.999,   20, 1000000),
    ('很慢(高精度)',   20.0, 0.0001, 0.999,   50, 2000000),
]

for name, T_start, T_end, cr, spt, ms in configs:
    t0 = time.time()
    result = simulated_annealing(
        linear, quadratic, 
        T_start=T_start, T_end=T_end,
        cooling_rate=cr, steps_per_temp=spt,
        max_steps=ms, seed=42, verbose=False
    )
    t1 = time.time() - t0
    print(f'{name:15s}: E={result.best_energy:10.2f}  T={t1:.1f}s  steps={result.n_steps}')
    
    # 多seed测试稳定性
    energies = []
    for s in [42, 123, 456, 789, 1024]:
        r2 = simulated_annealing(
            linear, quadratic,
            T_start=T_start, T_end=T_end,
            cooling_rate=cr, steps_per_temp=spt,
            max_steps=ms, seed=s, verbose=False
        )
        energies.append(r2.best_energy)
    print(f'  (5次seed: 平均={np.mean(energies):.2f}  std={np.std(energies):.2f}  最优={np.min(energies):.2f})')
    print()

# 也测试N=500
print('='*60)
print('N=500:')
linear500, quadratic500 = generate_random_ising(500, 0.03, 42)
print(f'原实验SA: E=-575.40, 时间=5.2s')
print(f'原实验QAOA: E=-584.29, 时间=267.8s')
print()

for name, T_start, T_end, cr, spt, ms in configs[:3]:
    t0 = time.time()
    result = simulated_annealing(
        linear500, quadratic500,
        T_start=T_start, T_end=T_end,
        cooling_rate=cr, steps_per_temp=spt,
        max_steps=ms, seed=42, verbose=False
    )
    t1 = time.time() - t0
    print(f'{name:15s}: E={result.best_energy:10.2f}  T={t1:.1f}s')
print()
print('结论：SA快是因为每次迭代只需O(N)而非O(2^N)，但原参数可能欠收敛。')
