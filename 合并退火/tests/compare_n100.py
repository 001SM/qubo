"""
N=100 对比：V6MP vs 经典SA vs 分支定界(BNB)
同一随机实例 (seed=42, density=0.15)
结果写 D:\玻色\合并退火\tests\compare_n100_result.txt
"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
sys.path.insert(0, r'D:\玻色\合并退火\experiments')

import numpy as np

LOG = r'D:\玻色\合并退火\tests\compare_n100_result.txt'

def log(msg):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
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

def qubo_energy(bits, h, J):
    """QUBO能量：bits in {0,1}"""
    return float(bits @ J @ bits + h @ bits)

# ═══════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════

if __name__ == '__main__':
    with open(LOG, 'w', encoding='utf-8') as f:
        f.write(f"=== N=100 对比实验 启动于 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")

    N = 100
    log(f"生成问题: N={N}, density=0.15, seed=42")
    h, J = generate_problem(N, seed=42)
    log(f"问题生成完成")

    results = {}

    # ── 1. V6MP ──────────────────────────
    log("=" * 50)
    log("1. 运行 V6MP...")
    from sa_iterative_v6mp import solve_with_sa_v6mp
    t0 = time.time()
    bits_v6mp, e_v6mp, _ = solve_with_sa_v6mp(
        h, J, verbose=True,
        max_qubits=20,
        n_repeats=100,
        sub_sa_runs=600,
        sub_sa_steps=80,
        merge_sa_steps=100,
        n_workers=6,
    )
    t_v6mp = time.time() - t0
    results['V6MP'] = (e_v6mp, t_v6mp)
    log(f"V6MP 完成: energy={e_v6mp:.4f}, time={t_v6mp:.2f}s")

    # ── 2. 经典SA（多配置并行）───
    log("=" * 50)
    log("2. 运行经典SA（多配置并行）...")
    from cls_sa_parallel import classical_sa_parallel
    t0 = time.time()
    # classical_sa_parallel 返回 (best_bits, best_energy)
    sa_bits, sa_e = classical_sa_parallel(h, J, n_workers=6, verbose=True)
    t_sa = time.time() - t0
    # 重新计算能量确保一致
    sa_e_check = qubo_energy(sa_bits, h, J)
    results['ClassicSA'] = (sa_e_check, t_sa)
    log(f"经典SA 完成: energy={sa_e_check:.4f}, time={t_sa:.2f}s")

    # ── 3. 分支定界 ──────────────────────
    log("=" * 50)
    log("3. 运行分支定界（BNB）...")
    from branch_and_bound import solve_bnb_iterative

    # 转换 QUBO → Ising（BNB用 s in {-1,+1}）
    # E_qubo = x^T J x + h^T x, x∈{0,1}
    # E_ising = s^T J_ising s + h_ising^T s, s∈{-1,+1}
    # 推导：x=(s+1)/2，代入后比较系数得：
    #   J_ising[i,j] = J[i,j] / 4
    #   h_ising[i]   = sum_j J[i,j] / 4 + h[i] / 2
    J_ising = J / 4.0
    h_ising = np.sum(J, axis=1) / 4.0 + h / 2.0

    t0 = time.time()
    s_bnb, e_bnb_ising, nodes, t_bnb = solve_bnb_iterative(
        J_ising, h_ising, time_limit=3600, verbose=True
    )
    # 转换 BNB 解回 QUBO 能量
    bits_bnb = (s_bnb + 1) // 2   # {-1,+1} → {0,1}
    e_bnb_qubo = qubo_energy(bits_bnb, h, J)
    results['BNB'] = (e_bnb_qubo, t_bnb)
    log(f"BNB 完成: energy(QUBO)={e_bnb_qubo:.4f}, time={t_bnb:.2f}s, nodes={nodes}")

    # ═══════════════════════════════════════════
    # 汇总
    # ═══════════════════════════════════════════
    log("=" * 50)
    log("汇总:")
    log(f"  BNB (精确解) : {results['BNB'][0]:.4f}  ({results['BNB'][1]:.1f}s)")
    log(f"  V6MP          : {results['V6MP'][0]:.4f}  ({results['V6MP'][1]:.1f}s)")
    log(f"  经典SA        : {results['ClassicSA'][0]:.4f}  ({results['ClassicSA'][1]:.1f}s)")

    bnb_e = results['BNB'][0]
    for name in ['V6MP', 'ClassicSA']:
        e = results[name][0]
        gap = (e - bnb_e) / max(abs(bnb_e), 1.0) * 100
        log(f"  {name} vs BNB: gap={gap:.2f}%")

    log("=" * 50)
    log("完成！")
