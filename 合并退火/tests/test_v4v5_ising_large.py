"""
SA V4 vs V5 大规模Ising模型对比测试
========================================
测试N=1000, 2000, 5000的随机Ising模型，对比：
  - 最终能量（越低越好）
  - 运行时间
  - 迭代轮数
  - 固定变量数

参考解：多次SA运行取最好结果（由于N太大，无法求精确解）
"""

import sys, os, time, random
import numpy as np

sys.path.insert(0, r"D:\玻色\合并退火")

from sa_iterative_v4 import sa_iterative_v4, SAIterResult
from sa_iterative_v5 import sa_iterative_v5, solve_with_sa_v5


# ═════════════════════════════════════════════════════════
# 生成随机Ising模型
# ═════════════════════════════════════════════════════════

def generate_ising_model(N, p_edge=0.05, seed=42):
    """
    生成随机Ising模型（QUBO形式）
    """
    np.random.seed(seed)
    
    linear = np.random.randn(N) * 0.5
    quadratic = np.zeros((N, N))
    
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < p_edge:
                J = np.random.randn() * 1.0
                quadratic[i, j] = J
                quadratic[j, i] = J
    
    n_edges = int(np.sum(np.triu(quadratic, 1) != 0))
    print(f"  生成Ising模型: N={N}, 边数={n_edges}, 边概率={p_edge}")
    
    return linear, quadratic


# ═════════════════════════════════════════════════════════
# 简化SA运行（用于计算参考解）
# ═════════════════════════════════════════════════════════

def sa_single_run(linear, quadratic, T_start=5.0, T_end=0.001, 
                  max_steps=None, seed=42):
    """
    单次SA运行（简化版，直接用矩阵计算能量）
    """
    N = len(linear)
    if max_steps is None:
        max_steps = N * 200
    
    rng = np.random.RandomState(seed)
    
    # 随机初始解
    bits = rng.randint(0, 2, N).astype(np.int8)
    
    # 计算初始能量: E = bits^T * quadratic * bits + linear^T * bits
    energy = float(bits @ quadratic @ bits + linear @ bits)
    
    best_bits = bits.copy()
    best_energy = energy
    
    # 退火调度: T(k) = T_start * (T_end/T_start)^(k/max_steps)
    T = T_start
    alpha = (T_end / T_start) ** (1.0 / max_steps)
    
    for step in range(max_steps):
        # 随机翻转一个bit
        idx = rng.randint(0, N)
        bits_new = bits.copy()
        bits_new[idx] = 1 - bits_new[idx]
        
        # 计算能量差（快速计算：只算和idx相关的项）
        delta = 0.0
        delta += linear[idx] * (2 * bits_new[idx] - 1)
        for j in range(N):
            if j != idx and abs(quadratic[idx, j]) > 1e-12:
                delta += quadratic[idx, j] * (2 * bits_new[idx] - 1) * (2 * bits[j] - 1)
        
        # Metropolis准则
        if delta < 0 or (T > 1e-12 and rng.rand() < np.exp(-delta / T)):
            bits = bits_new
            energy += delta
            
            if energy < best_energy:
                best_energy = energy
                best_bits = bits.copy()
        
        # 降温
        T *= alpha
    
    return best_bits, best_energy


def compute_reference_sa(linear, quadratic, n_runs=5, seed=42):
    """
    用多次SA运行计算参考解（取能量最低的解）
    """
    N = len(linear)
    best_energy = float('inf')
    best_bits = None
    
    for run_i in range(n_runs):
        sa_bits, sa_energy = sa_single_run(
            linear, quadratic,
            T_start=5.0, T_end=0.001,
            max_steps=N * 150,
            seed=seed + run_i
        )
        
        if sa_energy < best_energy:
            best_energy = sa_energy
            best_bits = sa_bits.copy()
    
    return best_energy, best_bits


# ═════════════════════════════════════════════════════════
# 单次测试
# ═════════════════════════════════════════════════════════

def test_single_v4v5(linear, quadratic, label="", n_runs=2):
    """
    对比V4和V5的单次测试
    """
    N = len(linear)
    results = {}
    
    for method_name, method_func, method_kwargs in [
        ("V4", sa_iterative_v4, {
            "boost_alpha": 1.0,
            "sa_steps_per_n": 80,  # 减少步数，加速测试
            "sa_steps_min": 3000,
            "verbose": False,
        }),
        ("V5", sa_iterative_v5, {
            "boost_alpha": 1.0,
            "sa_steps_per_n": 80,
            "sa_steps_min": 3000,
            "max_iter": 100,
            "conf_thresh_init": 0.95,
            "verbose": False,
        }),
    ]:
        energies = []
        times = []
        rounds_list = []
        
        for run_i in range(n_runs):
            t0 = time.time()
            
            result = method_func(linear, quadratic, **method_kwargs)
            
            elapsed = time.time() - t0
            
            energies.append(result.total_energy)
            times.append(elapsed)
            rounds_list.append(len(result.round_records))
            
            print(f"  [{method_name}] run{run_i+1}: "
                  f"能量={result.total_energy:.4f}, "
                  f"耗时={elapsed:.2f}s, "
                  f"轮数={len(result.round_records)}")
        
        results[method_name] = {
            "energy_mean": np.mean(energies),
            "energy_std": np.std(energies),
            "time_mean": np.mean(times),
            "time_std": np.std(times),
            "rounds_mean": np.mean(rounds_list),
            "rounds_std": np.std(rounds_list),
        }
    
    return results


# ═════════════════════════════════════════════════════════
# 主测试流程
# ═════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("SA V4 vs V5 大规模Ising模型对比测试")
    print("=" * 70)
    
    # 测试配置（先用小规模测试，确保代码能跑通）
    test_configs = [
        (300,  0.08, "N300-中等"),
        (500,  0.05, "N500-稀疏"),
        (1000, 0.03, "N1000-稀疏"),
        # (2000, 0.02, "N2000-稀疏"),  # 可选，耗时较长
    ]
    
    all_results = {}
    
    for N, p_edge, label in test_configs:
        print(f"\n{'─'*70}")
        print(f"测试: {label} (N={N})")
        print(f"{'─'*70}")
        
        # 生成Ising模型
        linear, quadratic = generate_ising_model(N, p_edge=p_edge, seed=42)
        
        # 计算参考解（多次SA取最好）
        print("计算参考解（5次SA取最好）...")
        t0 = time.time()
        ref_energy, ref_bits = compute_reference_sa(linear, quadratic, n_runs=5, seed=42)
        t_ref = time.time() - t0
        print(f"  参考能量: {ref_energy:.4f}, 耗时: {t_ref:.2f}s")
        
        # 对比V4和V5
        print(f"\n对比V4 vs V5（每版本跑2次取平均）...")
        results = test_single_v4v5(linear, quadratic, label=label, n_runs=2)
        
        # 记录结果
        all_results[label] = {
            "N": N,
            "ref_energy": ref_energy,
            "ref_time": t_ref,
            "V4": results["V4"],
            "V5": results["V5"],
        }
        
        # 输出本轮结果
        print(f"\n{'─'*70}")
        print(f"  {label} 结果汇总:")
        print(f"  参考能量: {ref_energy:.4f}")
        print(f"  V4: 能量={results['V4']['energy_mean']:.4f}±{results['V4']['energy_std']:.4f}, "
              f"时间={results['V4']['time_mean']:.2f}±{results['V4']['time_std']:.2f}s, "
              f"轮数={results['V4']['rounds_mean']:.1f}")
        print(f"  V5: 能量={results['V5']['energy_mean']:.4f}±{results['V5']['energy_std']:.4f}, "
              f"时间={results['V5']['time_mean']:.2f}±{results['V5']['time_std']:.2f}s, "
              f"轮数={results['V5']['rounds_mean']:.1f}")
        
        # 近似比（相对于参考解，越高越好）
        if ref_energy != 0:
            approx_v4 = min(results['V4']['energy_mean'] / ref_energy, 
                           ref_energy / results['V4']['energy_mean'])
            approx_v5 = min(results['V5']['energy_mean'] / ref_energy,
                           ref_energy / results['V5']['energy_mean'])
        else:
            approx_v4 = 1.0
            approx_v5 = 1.0
        
        print(f"  近似比: V4={approx_v4:.3f}, V5={approx_v5:.3f}")
        print(f"{'─'*70}")
    
    # ═════════════════════════════════════════════════════════
    # 最终汇总表
    # ═════════════════════════════════════════════════════════
    
    print(f"\n\n{'='*70}")
    print("最终汇总表")
    print(f"{'='*70}")
    print(f"{'测试':<20s} {'参考能量':>10s} {'V4能量':>10s} {'V5能量':>10s} {'V4时间':>8s} {'V5时间':>8s}")
    print(f"{'-'*70}")
    
    for label, res in all_results.items():
        print(f"{label:<20s} {res['ref_energy']:>10.4f} "
              f"{res['V4']['energy_mean']:>10.4f} "
              f"{res['V5']['energy_mean']:>10.4f} "
              f"{res['V4']['time_mean']:>7.1f}s "
              f"{res['V5']['time_mean']:>7.1f}s")
    
    print(f"{'='*70}")
    
    # 保存结果到文件
    result_file = r"D:\玻色\合并退火\test_v4v5_large_result.txt"
    with open(result_file, "w", encoding="utf-8") as f:
        f.write("SA V4 vs V5 大规模Ising模型对比测试结果\n")
        f.write("=" * 70 + "\n\n")
        
        for label, res in all_results.items():
            f.write(f"测试: {label}\n")
            f.write(f"  N={res['N']}, 参考能量={res['ref_energy']:.4f}\n")
            f.write(f"  V4: 能量={res['V4']['energy_mean']:.4f}±{res['V4']['energy_std']:.4f}, "
                    f"时间={res['V4']['time_mean']:.2f}s\n")
            f.write(f"  V5: 能量={res['V5']['energy_mean']:.4f}±{res['V5']['energy_std']:.4f}, "
                    f"时间={res['V5']['time_mean']:.2f}s\n")
            f.write("\n")
    
    print(f"\n结果已保存到: {result_file}")


if __name__ == "__main__":
    main()
