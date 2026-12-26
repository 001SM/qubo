"""
SA迭代消元 性能对比 Benchmark
===============================
对比四种方法：
  1. Pure-SA     — 直接对整个问题跑SA（无迭代消元框架）
  2. SA-v1-basic — SA迭代消元 基础版（固定20轮，无boost）
  3. SA-v4-boost — SA迭代消元 增强版（动态轮数+指数boost）
  4. Brute-Force — 暴力穷举（仅N≤25作为Ground Truth）

测试规模: N=20(精确对比), N=50, N=100, N=200, N=500

输出:
  D:\\中间产物\\sa_benchmark_report.txt  — 文字报告
  D:\\中间产物\\sa_benchmark.png        — 对比图（能量质量 + 时间）
"""

import sys, os, time, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

sys.path.insert(0, r'D:\玻色\合并退火')
from experiment_large_ising import generate_random_ising, qubo_energy, simulated_annealing
from sa_iterative_v1 import sa_iterative_v1, SAIterResult
from sa_iterative_v4 import sa_iterative_v4

OUTPUT_DIR = r'D:\中间产物'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════
# 暴力穷举（小N用）
# ═══════════════════════════════════════════════════════════

def bruteforce_solve(linear, quadratic):
    n = len(linear)
    best_e = float('inf')
    best_bits = None
    for k in range(1 << n):
        bits = np.array([(k >> i) & 1 for i in range(n)], dtype=int)
        e = qubo_energy(bits, linear, quadratic)
        if e < best_e:
            best_e = e
            best_bits = bits.copy()
    return best_bits, best_e


# ═══════════════════════════════════════════════════════════
# Pure-SA（不用迭代消元框架，直接跑SA多次取最好）
# ═══════════════════════════════════════════════════════════

def pure_sa_solve(linear, quadratic, n_runs=5, steps_per_n=500, verbose=False):
    """
    直接对整个问题跑SA，多次取最优。
    作为迭代消元框架的对比基准。
    """
    n = len(linear)
    max_steps = max(n * steps_per_n, 50000)
    T_start = 5.0
    T_end = 0.001
    
    t0 = time.time()
    best_e = float('inf')
    best_bits = None
    
    for r in range(n_runs):
        result = simulated_annealing(
            linear, quadratic,
            T_start=T_start, T_end=T_end,
            cooling_rate=(T_end / T_start) ** (1.0 / max_steps),
            steps_per_temp=1,
            max_steps=max_steps,
            seed=42 + r * 1000,
            verbose=False,
        )
        if result.best_energy < best_e:
            best_e = result.best_energy
            best_bits = result.best_bits.copy()
    
    total_time = time.time() - t0
    return best_bits, best_e, total_time


# ═══════════════════════════════════════════════════════════
# 主Benchmark
# ═══════════════════════════════════════════════════════════

@dataclass
class BenchResult:
    method    : str
    n         : int
    density   : float
    energy    : float
    ref_energy: float        # 参考能量（暴力穷举 或 pure_sa最优）
    gap_pct   : float        # (energy - ref_energy) / |ref_energy| * 100
    time_s    : float
    n_rounds  : int          # 迭代轮数（pure_sa=1）
    extra     : dict = field(default_factory=dict)


def run_benchmark(
    test_cases    : List[Tuple[int, float]],  # [(N, density), ...]
    n_seeds       : int   = 3,
    pure_sa_runs  : int   = 5,
    verbose_detail: bool  = False,
) -> List[BenchResult]:
    """
    对所有测试用例运行4种方法并收集结果。
    
    参数:
      test_cases    : 测试规模列表 [(N, density), ...]
      n_seeds       : 每个规模测试的随机种子数（取平均）
      pure_sa_runs  : Pure-SA的独立运行次数（取最优）
    """
    results = []
    report_lines = []

    report_lines.append("SA迭代消元 vs Pure-SA 性能对比报告")
    report_lines.append("=" * 70)
    report_lines.append(f"测试用例: {test_cases}")
    report_lines.append(f"种子数: {n_seeds}, Pure-SA runs: {pure_sa_runs}")
    report_lines.append("")

    for N, density in test_cases:
        print(f"\n{'#'*60}")
        print(f"### N={N}, density={density}")
        print(f"{'#'*60}")

        report_lines.append(f"\n=== N={N}, density={density} ===")

        # 收集所有种子的结果
        seed_results = {m: [] for m in ["brute", "pure_sa", "sa_v1", "sa_v4"]}

        for seed_idx in range(n_seeds):
            seed = 42 + seed_idx * 100
            linear, quadratic = generate_random_ising(N, density=density, seed=seed)

            # ── 暴力穷举（仅小N）
            if N <= 25:
                bf_bits, bf_e = bruteforce_solve(linear, quadratic)
                ref_energy = bf_e
                seed_results["brute"].append((bf_e, 0.0, 1))
            else:
                # 大N用Pure-SA (多次)的最优作为参考
                ref_energy = None

            # ── Pure-SA
            ps_bits, ps_e, ps_t = pure_sa_solve(
                linear, quadratic, n_runs=pure_sa_runs, verbose=verbose_detail
            )
            seed_results["pure_sa"].append((ps_e, ps_t, 1))
            if ref_energy is None:
                ref_energy = ps_e  # 大N用pure_sa作为参考

            # ── SA-v1
            r1 = sa_iterative_v1(
                linear, quadratic,
                vote_rounds=20,
                sa_steps_per_n=100,
                verbose=verbose_detail,
                base_seed=seed,
            )
            seed_results["sa_v1"].append((r1.total_energy, r1.total_time, len(r1.round_records)))

            # ── SA-v4
            r4 = sa_iterative_v4(
                linear, quadratic,
                boost_alpha=1.0,
                vote_rounds=None,  # 动态
                verbose=verbose_detail,
                base_seed=seed,
            )
            seed_results["sa_v4"].append((r4.total_energy, r4.total_time, len(r4.round_records)))

            print(f"  seed={seed}: ref={ref_energy:.2f}  "
                  f"pure_sa={ps_e:.2f}({ps_t:.1f}s)  "
                  f"v1={r1.total_energy:.2f}({r1.total_time:.1f}s,{len(r1.round_records)}轮)  "
                  f"v4={r4.total_energy:.2f}({r4.total_time:.1f}s,{len(r4.round_records)}轮)")

        # ── 汇总
        def avg_stats(lst):
            energies = [x[0] for x in lst]
            times    = [x[1] for x in lst]
            rounds   = [x[2] for x in lst]
            return np.mean(energies), np.mean(times), np.mean(rounds)

        ps_e_avg, ps_t_avg, _ = avg_stats(seed_results["pure_sa"])
        v1_e_avg, v1_t_avg, v1_r_avg = avg_stats(seed_results["sa_v1"])
        v4_e_avg, v4_t_avg, v4_r_avg = avg_stats(seed_results["sa_v4"])

        # 参考能量（取所有方法中最优）
        ref_e_for_gap = min(ps_e_avg, v1_e_avg, v4_e_avg)
        if seed_results["brute"]:
            bf_e_avg = np.mean([x[0] for x in seed_results["brute"]])
            ref_e_for_gap = bf_e_avg

        def gap(e, ref):
            if abs(ref) < 1e-6: return 0.0
            return (e - ref) / abs(ref) * 100

        # 存结果
        for method, (e, t, r) in [
            ("Pure-SA", (ps_e_avg, ps_t_avg, 1)),
            ("SA-v1",   (v1_e_avg, v1_t_avg, v1_r_avg)),
            ("SA-v4",   (v4_e_avg, v4_t_avg, v4_r_avg)),
        ]:
            results.append(BenchResult(
                method=method, n=N, density=density,
                energy=e, ref_energy=ref_e_for_gap,
                gap_pct=gap(e, ref_e_for_gap),
                time_s=t, n_rounds=int(round(r)),
            ))

        # 报告行
        if seed_results["brute"]:
            bf_e_avg = np.mean([x[0] for x in seed_results["brute"]])
            report_lines.append(f"  Brute-Force:  E={bf_e_avg:.4f}  (Ground Truth)")
        report_lines.append(f"  Pure-SA ({pure_sa_runs}runs): E={ps_e_avg:.4f}  gap={gap(ps_e_avg, ref_e_for_gap):+.1f}%  t={ps_t_avg:.2f}s")
        report_lines.append(f"  SA-v1-basic:  E={v1_e_avg:.4f}  gap={gap(v1_e_avg, ref_e_for_gap):+.1f}%  t={v1_t_avg:.2f}s  {v1_r_avg:.1f}轮")
        report_lines.append(f"  SA-v4-boost:  E={v4_e_avg:.4f}  gap={gap(v4_e_avg, ref_e_for_gap):+.1f}%  t={v4_t_avg:.2f}s  {v4_r_avg:.1f}轮")

    # 保存报告
    report_path = os.path.join(OUTPUT_DIR, 'sa_benchmark_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    print(f"\n报告已保存: {report_path}")

    return results


# ═══════════════════════════════════════════════════════════
# 绘图
# ═══════════════════════════════════════════════════════════

def plot_results(results: List[BenchResult], output_path: str):
    """生成对比图表（4个子图）"""
    
    # 按N整理数据
    Ns = sorted(set(r.n for r in results))
    methods = ["Pure-SA", "SA-v1", "SA-v4"]
    colors  = {"Pure-SA": "#1f77b4", "SA-v1": "#ff7f0e", "SA-v4": "#2ca02c"}
    markers = {"Pure-SA": "o", "SA-v1": "s", "SA-v4": "^"}

    def get(method, key):
        vals = []
        for n in Ns:
            row = next((r for r in results if r.n == n and r.method == method), None)
            vals.append(getattr(row, key) if row else None)
        return vals

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("SA Iterative Elimination: v1 vs v4 vs Pure-SA", fontsize=14, fontweight='bold')

    # ── 图1: 能量（绝对值，越低越好）
    ax = axes[0, 0]
    for m in methods:
        energies = get(m, "energy")
        ax.plot(Ns, energies, marker=markers[m], color=colors[m], linewidth=2, label=m)
    ax.set_xlabel("Problem Size N")
    ax.set_ylabel("Best Energy Found")
    ax.set_title("Solution Quality (lower = better)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── 图2: 能量gap（相对最优，越接近0越好）
    ax = axes[0, 1]
    for m in methods:
        gaps = get(m, "gap_pct")
        ax.plot(Ns, gaps, marker=markers[m], color=colors[m], linewidth=2, label=m)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Problem Size N")
    ax.set_ylabel("Energy Gap vs Best (%)")
    ax.set_title("Optimality Gap (lower = closer to optimal)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── 图3: 运行时间
    ax = axes[1, 0]
    for m in methods:
        times = get(m, "time_s")
        ax.plot(Ns, times, marker=markers[m], color=colors[m], linewidth=2, label=m)
    ax.set_xlabel("Problem Size N")
    ax.set_ylabel("Wall-clock Time (s)")
    ax.set_title("Computation Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # ── 图4: 质量/时间效率（能量gap per unit time）
    ax = axes[1, 1]
    x_pos = np.arange(len(Ns))
    bar_w = 0.25
    for mi, m in enumerate(methods):
        gaps  = get(m, "gap_pct")
        times = get(m, "time_s")
        # 效率分数: 1 / (1 + gap) — gap越小越好，归一化
        scores = []
        for g, t in zip(gaps, times):
            if g is None or t is None or t < 0.001:
                scores.append(0)
            else:
                scores.append(1.0 / (1.0 + max(g, 0) / 100.0))
        ax.bar(x_pos + mi * bar_w, scores, bar_w, color=colors[m], alpha=0.8, label=m)
    ax.set_xticks(x_pos + bar_w)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("Problem Size N")
    ax.set_ylabel("Quality Score  1/(1+gap)")
    ax.set_title("Solution Quality Score (higher = better)")
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存: {output_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════
# 额外：对比每轮的置信度演化（v1 vs v4，固定N=100）
# ═══════════════════════════════════════════════════════════

def plot_convergence_detail(N=100, density=0.05, seed=42):
    """绘制单个实例的收敛细节图"""
    linear, quadratic = generate_random_ising(N, density=density, seed=seed)

    r1 = sa_iterative_v1(linear, quadratic, verbose=False, base_seed=seed)
    r4 = sa_iterative_v4(linear, quadratic, verbose=False, base_seed=seed)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Convergence Detail (N={N}, density={density})", fontsize=12)

    # 图1: 每轮剩余变量数
    ax = axes[0]
    rounds1 = [rec.n_remaining for rec in r1.round_records]
    rounds4 = [rec.n_remaining for rec in r4.round_records]
    ax.plot(range(1, len(rounds1)+1), rounds1, 'o-', color='#ff7f0e', label='SA-v1')
    ax.plot(range(1, len(rounds4)+1), rounds4, 's-', color='#2ca02c', label='SA-v4')
    ax.set_xlabel("Round")
    ax.set_ylabel("Remaining Variables")
    ax.set_title("Variables Remaining per Round")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 图2: 每轮中位置信度
    ax = axes[1]
    confs1 = [rec.median_conf for rec in r1.round_records]
    confs4 = [rec.median_conf for rec in r4.round_records]
    ax.plot(range(1, len(confs1)+1), confs1, 'o-', color='#ff7f0e', label='SA-v1')
    ax.plot(range(1, len(confs4)+1), confs4, 's-', color='#2ca02c', label='SA-v4')
    ax.set_xlabel("Round")
    ax.set_ylabel("Median Confidence")
    ax.set_title("Voting Confidence per Round")
    ax.axhline(0.92, color='gray', linestyle='--', alpha=0.5, label='threshold=0.92')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.5, 1.0)

    # 图3: 每轮投票次数（v4动态 vs v1固定）
    ax = axes[2]
    vr1 = [rec.vote_rounds for rec in r1.round_records]
    vr4 = [rec.vote_rounds for rec in r4.round_records]
    ax.plot(range(1, len(vr1)+1), vr1, 'o-', color='#ff7f0e', label='SA-v1 (fixed)')
    ax.plot(range(1, len(vr4)+1), vr4, 's-', color='#2ca02c', label='SA-v4 (dynamic)')
    ax.set_xlabel("Round")
    ax.set_ylabel("Vote Rounds (SA runs)")
    ax.set_title("Sampling Rounds per Round")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f'sa_convergence_N{N}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"收敛图已保存: {out}")
    plt.close()

    # 打印汇总
    print(f"\n=== N={N} 收敛对比 ===")
    print(f"  SA-v1: {len(r1.round_records)}轮, E={r1.total_energy:.4f}, t={r1.total_time:.2f}s")
    print(f"  SA-v4: {len(r4.round_records)}轮, E={r4.total_energy:.4f}, t={r4.total_time:.2f}s")
    return r1, r4


# ═══════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("SA迭代消元 Benchmark")
    print("=" * 60)

    # 测试用例配置
    TEST_CASES = [
        (20,  0.3),   # 小N，有Ground Truth（暴力穷举）
        (50,  0.1),   # 小-中
        (100, 0.05),  # 中
        (200, 0.03),  # 中-大
        (500, 0.02),  # 大
    ]

    N_SEEDS = 3   # 每个规模测3个种子取平均

    print(f"测试规模: {TEST_CASES}")
    print(f"每规模种子数: {N_SEEDS}")

    # 运行benchmark
    results = run_benchmark(
        TEST_CASES,
        n_seeds=N_SEEDS,
        pure_sa_runs=5,
        verbose_detail=False,
    )

    # 生成图表
    plot_path = os.path.join(OUTPUT_DIR, 'sa_benchmark.png')
    plot_results(results, plot_path)

    # 生成收敛细节图（N=100）
    print("\n--- 生成收敛细节图 (N=100) ---")
    plot_convergence_detail(N=100, density=0.05, seed=42)

    print(f"\n完成！结果保存在 {OUTPUT_DIR}")
