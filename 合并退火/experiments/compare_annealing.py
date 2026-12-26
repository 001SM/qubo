"""
退火机规模对比实验
==================
模拟两种量子退火机场景：
  A. 小规模退火机（10个量子比特）：用迭代消元框架，每轮把大问题拆成10变量子问题
  B. 大规模退火机（1000个量子比特）：直接对整个问题做模拟退火（Pure-SA）

对比维度：
  1. 解质量（能量，gap=偏离最优解的百分比）
  2. 求解时间
  3. 收敛行为（迭代消元的轮次 vs 纯SA的步数）

同时跑 SA-v1（基础迭代消元）和 SA-v4（增强迭代消元）做三方对比。
"""

import sys, time, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, r'D:\玻色\合并退火')
from experiment_large_ising import generate_random_ising, qubo_energy, simulated_annealing
from sa_iterative_v1 import solve_with_sa_v1
from sa_iterative_v4 import solve_with_sa_v4
from qaoa_iterative_v3 import solve_bruteforce

OUTPUT_DIR = r'D:\中间产物'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def run_comparison(n_vars=1000, density=0.05, seed=42):
    """
    主对比函数。
    
    参数:
      n_vars  : 变量数（模拟退火机的参数规模）
      density : Ising图边密度
      seed    : 随机种子
    """
    print(f"\n{'='*70}")
    print(f"  退火机规模对比实验")
    print(f"  变量数(参数数): {n_vars}")
    print(f"  边密度: {density*100:.0f}%")
    print(f"  模拟小退火机量子比特数: 10")
    print(f"  模拟大退火机量子比特数: {n_vars}（直接整图退火）")
    print(f"{'='*70}")

    # ── 1. 生成问题 ──
    print(f"\n[1] 生成随机稀疏Ising模型...")
    linear, quadratic = generate_random_ising(n_vars, density, seed)
    n_edges = int(np.count_nonzero(np.triu(quadratic, 1)))
    print(f"  变量: {n_vars}, 边数: {n_edges}")

    # ── 2. 纯SA（模拟大规模退火机直接退火）──
    print(f"\n[2] 纯模拟退火（Pure-SA，模拟{n_vars}比特退火机直接退火）...")
    max_steps = min(500000, n_vars * 500)
    t0 = time.time()
    sa_result = simulated_annealing(
        linear, quadratic,
        T_start=5.0, T_end=0.001,
        cooling_rate=0.9995,
        max_steps=max_steps,
        seed=seed,
        verbose=True,
    )
    sa_time = time.time() - t0
    sa_energy = sa_result.best_energy
    sa_bits = sa_result.best_bits
    print(f"  纯SA结果: 能量={sa_energy:.4f}, 时间={sa_time:.1f}s, 步数={sa_result.n_steps}")

    # ── 3. SA-v1 迭代消元（模拟10比特小退火机 + 消元框架）──
    print(f"\n[3] SA-v1迭代消元（模拟10比特退火机 + 迭代消元框架）...")
    t0 = time.time()
    v1_bits, v1_energy, v1_result = solve_with_sa_v1(
        linear, quadratic, verbose=True
    )
    v1_time = time.time() - t0
    print(f"  SA-v1结果: 能量={v1_energy:.4f}, 时间={v1_time:.1f}s, 轮数={len(v1_result.round_records)}")

    # ── 4. SA-v4 迭代消元（模拟10比特小退火机 + 消元框架 + 增强）──
    print(f"\n[4] SA-v4迭代消元（模拟10比特退火机 + 迭代消元框架 + 指数增强）...")
    t0 = time.time()
    v4_bits, v4_energy, v4_result = solve_with_sa_v4(
        linear, quadratic, verbose=True
    )
    v4_time = time.time() - t0
    print(f"  SA-v4结果: 能量={v4_energy:.4f}, 时间={v4_time:.1f}s, 轮数={len(v4_result.round_records)}")

    # ── 5. 计算gap（以三者中最优能量为基准）──
    best_energy = min(sa_energy, v1_energy, v4_energy)

    def calc_gap(e):
        """gap = (当前能量 - 最优能量) / |最优能量| * 100%"""
        return (e - best_energy) / max(abs(best_energy), 1e-12) * 100

    sa_gap  = calc_gap(sa_energy)
    v1_gap  = calc_gap(v1_energy)
    v4_gap  = calc_gap(v4_energy)

    # ── 6. 汇总 ──
    print(f"\n{'='*70}")
    print(f"  对比结果汇总 (N={n_vars})")
    print(f"{'='*70}")
    print(f"  {'方法':<30} {'能量':>12} {'gap(偏离最优百分比)':>15} {'时间(秒)':>10} {'轮数':>6}")
    print(f"  {'-'*75}")
    print(f"  {'纯SA(模拟'+str(n_vars)+'比特退火机)':<30} {sa_energy:>12.2f} {sa_gap:>14.2f}% {sa_time:>10.1f} {'N/A':>6}")
    print(f"  {'SA-v1(模拟10比特+迭代消元)':<30} {v1_energy:>12.2f} {v1_gap:>14.2f}% {v1_time:>10.1f} {len(v1_result.round_records):>6}")
    print(f"  {'SA-v4(模拟10比特+迭代消元+增强)':<30} {v4_energy:>12.2f} {v4_gap:>14.2f}% {v4_time:>10.1f} {len(v4_result.round_records):>6}")
    print(f"  {'-'*75}")
    print(f"  最优能量: {best_energy:.2f}")

    # 迭代消元 vs 纯SA 的提升
    print(f"\n  迭代消元框架 vs 纯SA 对比:")
    print(f"    SA-v1 vs 纯SA: 能量差={v1_energy - sa_energy:.2f}, "
          f"{'v1更优' if v1_energy < sa_energy else '纯SA更优'}, "
          f"速度比={sa_time/v1_time:.1f}x")
    print(f"    SA-v4 vs 纯SA: 能量差={v4_energy - sa_energy:.2f}, "
          f"{'v4更优' if v4_energy < sa_energy else '纯SA更优'}, "
          f"速度比={sa_time/v4_time:.1f}x")

    # ── 7. 画图 ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 子图1: 能量对比
    methods = ['纯SA\n(模拟'+str(n_vars)+'比特)', 'SA-v1\n(10比特+消元)', 'SA-v4\n(10比特+消元+增强)']
    energies = [sa_energy, v1_energy, v4_energy]
    gaps = [sa_gap, v1_gap, v4_gap]
    colors = ['#ff6b6b', '#4ecdc4', '#45b7d1']

    ax1 = axes[0]
    bars = ax1.bar(methods, energies, color=colors, edgecolor='black', linewidth=0.8)
    ax1.set_ylabel('能量（越低越好）', fontsize=12)
    ax1.set_title(f'解质量对比 (N={n_vars}, 密度={density*100:.0f}%)', fontsize=13)
    for bar, e, g in zip(bars, energies, gaps):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{e:.1f}\n(gap={g:+.2f}%)', ha='center', va='bottom', fontsize=10)

    # 子图2: 时间对比
    times = [sa_time, v1_time, v4_time]
    ax2 = axes[1]
    bars2 = ax2.bar(methods, times, color=colors, edgecolor='black', linewidth=0.8)
    ax2.set_ylabel('时间（秒）', fontsize=12)
    ax2.set_title('求解时间对比', fontsize=13)
    for bar, t in zip(bars2, times):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{t:.1f}s', ha='center', va='bottom', fontsize=11)

    # 子图3: 迭代消元收敛曲线
    ax3 = axes[2]
    if v1_result.round_records:
        v1_rounds = [r.round_num for r in v1_result.round_records]
        v1_remaining = [r.n_remaining for r in v1_result.round_records]
        ax3.plot(v1_rounds, v1_remaining, 'o-', color='#4ecdc4', label='SA-v1(基础版)', linewidth=2, markersize=6)
    if v4_result.round_records:
        v4_rounds = [r.round_num for r in v4_result.round_records]
        v4_remaining = [r.n_remaining for r in v4_result.round_records]
        ax3.plot(v4_rounds, v4_remaining, 's-', color='#45b7d1', label='SA-v4(增强版)', linewidth=2, markersize=6)
    ax3.set_xlabel('迭代轮次', fontsize=12)
    ax3.set_ylabel('剩余未固定变量数', fontsize=12)
    ax3.set_title('迭代消元收敛过程', fontsize=13)
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'annealing_comparison_N' + str(n_vars) + '.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  图表已保存: {fig_path}")

    # ── 8. 保存文本报告 ──
    report_path = OUTPUT_DIR + r'\annealing_comparison_N' + str(n_vars) + '_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"退火机规模对比实验报告\n")
        f.write(f"{'='*70}\n")
        f.write(f"变量数(参数数): {n_vars}\n")
        f.write(f"边密度: {density*100:.0f}%\n")
        f.write(f"边数: {n_edges}\n")
        f.write(f"模拟小退火机量子比特数: 10\n")
        f.write(f"模拟大退火机量子比特数: {n_vars}\n")
        f.write(f"{'='*70}\n\n")
        f.write(f"{'方法':<35} {'能量':>12} {'gap':>10} {'时间(秒)':>10} {'轮数':>6}\n")
        f.write(f"{'-'*75}\n")
        f.write(f"{'纯SA(模拟'+str(n_vars)+'比特退火机)':<35} {sa_energy:>12.2f} {sa_gap:>9.2f}% {sa_time:>10.1f} {'N/A':>6}\n")
        f.write(f"{'SA-v1(10比特+迭代消元)':<35} {v1_energy:>12.2f} {v1_gap:>9.2f}% {v1_time:>10.1f} {len(v1_result.round_records):>6}\n")
        f.write(f"{'SA-v4(10比特+迭代消元+增强)':<35} {v4_energy:>12.2f} {v4_gap:>9.2f}% {v4_time:>10.1f} {len(v4_result.round_records):>6}\n")
        f.write(f"{'-'*75}\n")
        f.write(f"最优能量: {best_energy:.2f}\n\n")
        f.write(f"迭代消元 vs 纯SA 对比:\n")
        f.write(f"  SA-v1 vs 纯SA: 能量差={v1_energy - sa_energy:.2f}, "
                f"{'v1更优' if v1_energy < sa_energy else '纯SA更优'}, "
                f"速度比={sa_time/v1_time:.1f}x\n")
        f.write(f"  SA-v4 vs 纯SA: 能量差={v4_energy - sa_energy:.2f}, "
                f"{'v4更优' if v4_energy < sa_energy else '纯SA更优'}, "
                f"速度比={sa_time/v4_time:.1f}x\n\n")
        f.write(f"SA-v1 迭代详情:\n")
        for r in v1_result.round_records:
            f.write(f"  第{r.round_num}轮: 剩余{r.n_remaining}→固定{r.n_fixed_this}, "
                    f"中位置信度={r.median_conf:.3f}, 阈值={r.threshold:.3f}, "
                    f"耗时={r.time_s:.1f}s\n")
        f.write(f"\nSA-v4 迭代详情:\n")
        for r in v4_result.round_records:
            f.write(f"  第{r.round_num}轮: 剩余{r.n_remaining}→固定{r.n_fixed_this}, "
                    f"中位置信度={r.median_conf:.3f}, 阈值={r.threshold:.3f}, "
                    f"耗时={r.time_s:.1f}s\n")
    print(f"  报告已保存: {report_path}")

    return {
        'n_vars': n_vars,
        'sa_energy': sa_energy, 'sa_time': sa_time, 'sa_gap': sa_gap,
        'v1_energy': v1_energy, 'v1_time': v1_time, 'v1_gap': v1_gap,
        'v4_energy': v4_energy, 'v4_time': v4_time, 'v4_gap': v4_gap,
        'best_energy': best_energy,
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='退火机规模对比实验')
    parser.add_argument('--n', type=int, default=1000, help='变量数（默认1000）')
    parser.add_argument('--density', type=float, default=0.05, help='边密度')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    result = run_comparison(n_vars=args.n, density=args.density, seed=args.seed)
