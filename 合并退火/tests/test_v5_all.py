"""
v5 全对比测试
============
测试 8 种策略组合 vs 基线（v4），每种策略 5 次取平均。

策略清单:
  0. 基线(v4)   : 动态投票 + 指数增强（无新特性）
  1. A(回溯)    : 回溯机制
  2. B(谱聚类)  : 谱聚类图划分
  3. C(权重置信): 置信度联合边权重
  4. A+B        : 回溯 + 谱聚类
  5. A+C        : 回溯 + 权重置信
  6. B+C        : 谱聚类 + 权重置信
  7. A+B+C      : 全合并

测试规模: 60var, 80var
每策略跑 5 次
"""

import sys, os, time, random
import numpy as np

sys.path.insert(0, r"D:\玻色\合并退火")

from qaoa_iterative_v3 import (
    QuboGraph, iterative_elimination,
    compute_dynamic_vote_rounds, solve_classical,
    load_ising_data, extract_subproblem,
)
from qaoa_iterative_v5 import (
    iterative_elimination_v5, run_single_test,
)

N_RUNS = 5


def build_problem(n_vars: int, offset: int = 0):
    """构建测试问题，复用 v4 相同的生成逻辑。"""
    np.random.seed(42)
    random.seed(42)

    objective_diag, constraint_sparse = load_ising_data(
        r"D:\玻色\合并退火\data", "A_constraint_old.npz", "A_obj1.npz"
    )

    sub_linear, sub_constraint_quad = extract_subproblem(
        objective_diag, constraint_sparse,
        n_vars=n_vars, start_idx=offset, penalty=1.0,
    )

    linear = np.zeros(n_vars)
    quad = np.zeros((n_vars, n_vars))

    for i in range(n_vars):
        linear[i] = np.random.choice([-0.5, 0.8, -1.0, 1.2, -0.3]) * (i % 3 + 1) * 0.5

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if sub_constraint_quad[i, j] != 0:
                w = np.random.choice([-0.4, 0.6, -0.8, 1.0, -0.2]) * 0.5
                quad[i, j] = w
                quad[j, i] = w

    ref_bits, ref_energy = solve_classical(linear, quad, maxiter=500, popsize=30)
    n_params = int(np.sum(np.triu(quad, 1) != 0)) + int(np.sum(np.abs(linear) > 1e-12))

    return linear, quad, ref_bits, ref_energy, n_params


def run_baseline(linear, quad, n_vars, ref_bits, n_runs=N_RUNS):
    """v4 基线（动态投票 + 增强，无新特性）"""
    matches = []
    times = []
    for i in range(n_runs):
        g = QuboGraph.from_matrix(linear, quad)
        t0 = time.time()
        result, _ = iterative_elimination(
            g, max_qubits=10, vote_rounds=None,
            boost_alpha=1.0, verbose=False,
        )
        t = time.time() - t0
        rv = np.array([result.get(k, 0) for k in range(n_vars)])
        mr = float(np.sum(rv == ref_bits)) / n_vars
        matches.append(mr)
        times.append(t)
        print(f"    [基线v4] run{i+1}: {mr*100:.1f}% | {t:.2f}s")
    return float(np.mean(matches)), float(np.std(matches)), float(np.mean(times))


def run_v5_variant(linear, quad, n_vars, ref_bits, bt, sp, wc, label, n_runs=N_RUNS):
    """v5 变体测试"""
    return run_single_test(linear, quad, n_vars, ref_bits, n_runs,
                           use_backtrack=bt, use_spectral=sp,
                           use_weight_conf=wc, label=label)


def main():
    print("=" * 75)
    print("v5 全对比测试 — 8 策略 × 2 规模 × 5 轮")
    print("=" * 75)

    # 策略定义: (label, use_backtrack, use_spectral, use_weight_conf)
    strategies = [
        ("基线(v4)    ", False, False, False),  # 特殊处理：用 v4 函数
        ("A.回溯      ", True,  False, False),
        ("B.谱聚类    ", False, True,  False),
        ("C.权重置信  ", False, False, True),
        ("A+B         ", True,  True,  False),
        ("A+C         ", True,  False, True),
        ("B+C         ", False, True,  True),
        ("A+B+C(全合并)", True,  True,  True),
    ]

    all_summary: Dict[str, Dict[int, Tuple[float, float, float]]] = {}

    for nv, offset in [(60, 0), (80, 1000)]:
        print(f"\n{'='*75}")
        print(f"规模: {nv} 变量")
        print(f"{'='*75}")

        linear, quad, ref_bits, ref_energy, n_params = build_problem(nv, offset)
        print(f"  参数数: {n_params}, 参考能量: {ref_energy:.2f}")
        print()

        for label, bt, sp, wc in strategies:
            if label == "基线(v4)    ":
                avg_mr, std_mr, avg_t = run_baseline(linear, quad, nv, ref_bits)
            else:
                avg_mr, std_mr, avg_t = run_v5_variant(
                    linear, quad, nv, ref_bits, bt, sp, wc, label
                )

            if label not in all_summary:
                all_summary[label] = {}
            all_summary[label][nv] = (avg_mr, std_mr, avg_t)

            print(f"  >> {label}: {avg_mr*100:.1f}% ±{std_mr*100:.1f}% | {avg_t:.2f}s")
            print()

    # ═══════════════════════════════════════════════════════════════════
    # 汇总表
    # ═══════════════════════════════════════════════════════════════════
    print(f"\n{'='*75}")
    print("最终汇总")
    print(f"{'='*75}")
    print(f"{'策略':20s} {'60var匹配率':>12s} {'60var±std':>10s} "
          f"{'80var匹配率':>12s} {'80var±std':>10s}")
    print(f"{'-'*68}")

    # 找基线做差值
    base60_mr = all_summary["基线(v4)    "][60][0]
    base80_mr = all_summary["基线(v4)    "][80][0]

    for label, _, _, _ in strategies:
        mr60, sd60, _ = all_summary[label][60]
        mr80, sd80, _ = all_summary[label][80]
        d60 = mr60 - base60_mr
        d80 = mr80 - base80_mr
        delta60 = f"{d60*100:+.1f}pp" if abs(d60) > 0.001 else "  --"
        delta80 = f"{d80*100:+.1f}pp" if abs(d80) > 0.001 else "  --"
        print(f"{label:20s} {mr60*100:9.1f}% {sd60*100:8.1f}% "
              f"{mr80*100:9.1f}% {sd80*100:8.1f}% "
              f" Δ60={delta60:>6s} Δ80={delta80:>6s}")

    print(f"{'='*75}")

    # ═══════════════════════════════════════════════════════════════════
    # 单特性增益
    # ═══════════════════════════════════════════════════════════════════
    print(f"\n单特性增益分析:")
    print(f"  A(回溯)  : 60var={all_summary['A.回溯      '][60][0]*100-base60_mr*100:+.1f}pp "
          f"80var={all_summary['A.回溯      '][80][0]*100-base80_mr*100:+.1f}pp")
    print(f"  B(谱聚类): 60var={all_summary['B.谱聚类    '][60][0]*100-base60_mr*100:+.1f}pp "
          f"80var={all_summary['B.谱聚类    '][80][0]*100-base80_mr*100:+.1f}pp")
    print(f"  C(权重)  : 60var={all_summary['C.权重置信  '][60][0]*100-base60_mr*100:+.1f}pp "
          f"80var={all_summary['C.权重置信  '][80][0]*100-base80_mr*100:+.1f}pp")
    print(f"  A+B+C    : 60var={all_summary['A+B+C(全合并)'][60][0]*100-base60_mr*100:+.1f}pp "
          f"80var={all_summary['A+B+C(全合并)'][80][0]*100-base80_mr*100:+.1f}pp")

    print(f"\n{'='*75}")
    print("测试完成")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()
