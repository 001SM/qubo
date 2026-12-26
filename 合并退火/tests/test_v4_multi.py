"""
v4 对比测试 - 多轮版（每策略5次取平均）
"""
import sys, os, time, random
import numpy as np

sys.path.insert(0, r"D:\玻色\合并退火")
from qaoa_iterative_v3 import (
    QuboGraph, iterative_elimination,
    compute_dynamic_vote_rounds,
    solve_classical,
    load_ising_data, extract_subproblem,
)

N_RUNS = 5  # 每策略跑5次

def build_test(n_vars, offset):
    """构建测试问题，返回 (linear, quad, ref_bits, n_params)"""
    np.random.seed(42); random.seed(42)

    objective_diag, constraint_sparse = load_ising_data(
        r"D:\玻色\合并退火\data", "A_constraint_old.npz", "A_obj1.npz"
    )
    start_idx = int(offset) if offset else 0
    sub_linear, sub_constraint_quad = extract_subproblem(
        objective_diag, constraint_sparse,
        n_vars=n_vars, start_idx=start_idx, penalty=1.0
    )

    linear = np.zeros(n_vars)
    quad = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        linear[i] = np.random.choice([-0.5, 0.8, -1.0, 1.2, -0.3]) * (i % 3 + 1) * 0.5
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if sub_constraint_quad[i, j] != 0:
                w = np.random.choice([-0.4, 0.6, -0.8, 1.0, -0.2]) * 0.5
                quad[i, j] = w; quad[j, i] = w

    ref_bits, ref_energy = solve_classical(linear, quad, maxiter=500, popsize=30)
    n_params = int(np.sum(np.triu(quad, 1) != 0)) + int(np.sum(np.abs(linear) > 1e-12))
    return linear, quad, ref_bits, ref_energy, n_params


def run_strategy(linear, quad, n_vars, ref_bits, vote_rounds, boost_alpha, label):
    """跑5次，返回(平均匹配率, 平均耗时, 每次匹配率列表)"""
    matches = []; times = []
    for i in range(N_RUNS):
        g = QuboGraph.from_matrix(linear, quad)
        t0 = time.time()
        result, _ = iterative_elimination(
            g, max_qubits=10, vote_rounds=vote_rounds,
            boost_alpha=boost_alpha, min_coappear=3, verbose=False
        )
        t = time.time() - t0
        rv = np.array([result.get(k, 0) for k in range(n_vars)])
        mr = np.sum(rv == ref_bits) / n_vars
        matches.append(mr); times.append(t)
        print(f"    [{label}] run{i+1}: {mr*100:.1f}% | {t:.2f}s")
    return matches, times


def main():
    print("=" * 65)
    print(f"v4 多轮对比测试 (每策略{N_RUNS}次)")
    print("=" * 65)

    for nv, offset in [(60, 0), (80, 1000)]:
        linear, quad, ref_bits, ref_energy, n_params = build_test(nv, offset)
        print(f"\n{'='*65}")
        print(f"测试: {nv}变量, {n_params}参数, 参考能量={ref_energy:.2f}")
        print(f"{'='*65}")

        all_results = {}
        for label, vr, ba in [
            ("A.固定10轮       ", 10, 0.0),
            ("B.动态投票       ", None, 0.0),
            ("C.动态+增强(1.0) ", None, 1.0),
        ]:
            matches, times = run_strategy(linear, quad, nv, ref_bits, vr, ba, label)
            avg_mr = np.mean(matches); std_mr = np.std(matches)
            avg_t = np.mean(times)
            vr_disp = f"~{compute_dynamic_vote_rounds(nv,10,3)}轮" if vr is None else f"{vr}轮"
            all_results[label] = (avg_mr, std_mr, avg_t, matches)
            print(f"  >> 平均: {avg_mr*100:.1f}% ±{std_mr*100:.1f}% | {avg_t:.2f}s | {vr_disp}")

        # 汇总行
        print(f"\n  {'策略':22s} {'均值':>8s} {'±std':>8s} {'耗时':>7s} {'各次结果':>30s}")
        print(f"  {'-'*75}")
        for label, vr, ba in [
            ("A.固定10轮       ", 10, 0.0),
            ("B.动态投票       ", None, 0.0),
            ("C.动态+增强(1.0) ", None, 1.0),
        ]:
            avg_mr, std_mr, avg_t, ms = all_results[label]
            vals = " ".join(f"{m*100:.0f}" for m in ms)
            print(f"  {label} {avg_mr*100:7.1f}% {std_mr*100:7.1f}% {avg_t:6.2f}s   [{vals}]")

    # ── 最终汇总表 ──
    print(f"\n{'='*65}")
    print("最终汇总")
    print(f"{'='*65}")
    print(f"{'策略':22s} {'60var':>10s} {'80var':>10s}")

    summary = {}
    for nv, offset in [(60,0), (80,1000)]:
        linear, quad, ref_bits, _, _ = build_test(nv, offset)
        for label, vr, ba in [
            ("固定10轮", 10, 0.0),
            ("动态投票", None, 0.0),
            ("动态+增强", None, 1.0),
        ]:
            ms, _ = run_strategy(linear, quad, nv, ref_bits, vr, ba, label)
            if label not in summary: summary[label] = {}
            summary[label][nv] = np.mean(ms)

    for label in ["固定10轮", "动态投票", "动态+增强"]:
        m60 = summary[label].get(60,0); m80 = summary[label].get(80,0)
        print(f"{label:22s} {m60*100:9.1f}% {m80*100:9.1f}%")

    print(f"\n动态投票 N=60→{compute_dynamic_vote_rounds(60,10,3)}轮, N=80→{compute_dynamic_vote_rounds(80,10,3)}轮")
    print("=" * 65)


if __name__ == "__main__":
    main()
