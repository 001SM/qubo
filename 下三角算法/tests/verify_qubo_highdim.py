# -*- coding: utf-8 -*-
"""
高维推广验证：一元松弛不等式约束 QUBO 编码
（前作 verify_qubo_inequality.py 仅做 n=5 全空间穷举，本脚本推到高维）

验证手段（无法 2^N 穷举时的等价严格性）：
  1. 矩阵-表达式逐点一致性：E_QUBO(z) == (a·z - C)^2 对随机 z 逐点成立
     （小规模已穷举证明 代数恒等式，大规模只需验证矩阵装配无误）
  2. 构造性零能：可行 x 构造 y，罚项精确为 0
  3. 解析最小罚项：不可行 x 的 min_y 罚项 == viol^2（违反量平方）

覆盖维度：
  A. 大规模单约束：n=50/120/300，加权，<= 与 >= 双方向
  B. 多约束联合：r=4 混合方向约束共享变量，联合矩阵
  C. 多维变量矩阵：x in {0,1}^{n×k}（行至多选一 + 列容量），下标高维推广
  D. SA 实战：n=60 加权背包，DP 精确解 vs QUBO+SA，验证编码在真实求解器下的可用性
"""
import numpy as np

rng = np.random.default_rng(20260911)
PASS = []
FAIL = []

def report(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

# ---------------------------------------------------------------- 通用装配
def slack_size(w, C, direction):
    """一元松弛所需 y 个数（整数权重 w>=0）"""
    if direction == 'le':
        return int(C)                      # 松弛值域 [0, C]
    else:
        return int(np.sum(w)) - int(C)     # 松弛值域 [0, W-C]

def build_joint(n_x, cons):
    """cons: list of (w 向量(len n_x), C, 'le'/'ge')
    返回 (Q, offsets, ms, Cs, dirs)
    变量顺序 z = [x, y_1, ..., y_r]；E(z) = sum_r (a_r·z - C_r)^2
    矩阵能量 z·Q·z 已扣除常数 sum C_r^2"""
    ms = [slack_size(w, C, d) for (w, C, d) in cons]
    offsets = np.cumsum([0] + ms[:-1]) if len(ms) > 1 else [0]
    N = n_x + sum(ms)
    Q = np.zeros((N, N))
    for (w, C, d), m, off in zip(cons, ms, offsets):
        s = 1 if d == 'le' else -1
        a = np.zeros(N)
        a[:n_x] = w
        a[n_x + off: n_x + off + m] = s
        Qr = np.outer(a, a)
        np.fill_diagonal(Qr, a * a - 2 * C * a)
        Q += Qr
    return Q, offsets, ms, N

def expr_value(w, C, direction, x, ycount):
    """直接按定义计算 (w·x ± |y| - C)^2"""
    s = int(w @ x)
    return (s + ycount - C) ** 2 if direction == 'le' else (s - ycount - C) ** 2

def optimal_ycount(w, C, direction, x):
    """给定 x，使罚项最小的 |y|（一元松弛下 |y| 可取 [0,m] 任意整数）"""
    s = int(w @ x)
    if direction == 'le':
        return max(0, C - s) if s <= C else 0
    else:
        return max(0, s - C) if s >= C else 0

# ================================================================ A 大规模单约束
def check_A():
    print("\n===== A. 大规模单约束（高维超立方体） =====")
    for n in [50, 120, 300]:
        w = rng.integers(1, 21, size=n).astype(np.int64)
        W = int(w.sum())
        for direction in ['le', 'ge']:
            C = W // 3 if direction == 'le' else 2 * W // 3
            Q, _, ms, N = build_joint(n, [(w, C, direction)])
            m = ms[0]
            tag = f"n={n}, {direction}, C={C}, y维数={m}, 总变量={N}"

            # A1 矩阵-表达式一致性（200 随机 z 全覆盖）
            ok = True
            for _ in range(200):
                z = rng.integers(0, 2, size=N)
                e_mat = float(z @ Q @ z) + C * C
                s = int(w @ z[:n]) + (int(z[n:].sum()) if direction == 'le' else -int(z[n:].sum()))
                if abs(e_mat - (s - C) ** 2) > 1e-6:
                    ok = False
                    break
            report(f"A1 一致性 {tag}", ok)

            # A2 构造性零能 + 解析最小罚项（300 随机 x）
            zero_ok, minp_ok, nfeas, ninfeas = True, True, 0, 0
            for _ in range(300):
                x = rng.integers(0, 2, size=n)
                s_x = int(w @ x)
                feas = (s_x <= C) if direction == 'le' else (s_x >= C)
                ycnt = optimal_ycount(w, C, direction, x)
                y = np.zeros(m, dtype=np.int64)
                y[:ycnt] = 1
                z = np.concatenate([x, y])
                e_mat = float(z @ Q @ z) + C * C
                viol = abs(s_x - C) if not feas else 0
                if feas:
                    nfeas += 1
                    if e_mat != 0.0:
                        zero_ok = False
                else:
                    ninfeas += 1
                    if e_mat != viol * viol:
                        minp_ok = False
            report(f"A2 零能==可行集 {tag}", zero_ok, f"可行{nfeas}/不可行{ninfeas}")
            report(f"A3 最小罚项=viol^2 {tag}", minp_ok)

    # A4 单比特翻转能隙（计数约束 uniform barrier）
    n, C = 100, 40
    w = np.ones(n, dtype=np.int64)
    Q, _, ms, N = build_joint(n, [(w, C, 'le')])
    x = np.zeros(n, dtype=np.int64); x[:20] = 1          # |x|=20, y=20 个1 -> 零能
    y = np.zeros(C, dtype=np.int64); y[:20] = 1
    z = np.concatenate([x, y])
    assert float(z @ Q @ z) + C * C == 0
    barriers = set()
    for k in range(N):
        zz = z.copy(); zz[k] ^= 1
        barriers.add(int(float(zz @ Q @ zz) + C * C))
    report("A4 零能态单翻转能隙==1（计数约束）", barriers == {1}, f"能隙集合={sorted(barriers)}")

# ================================================================ B 多约束联合
def check_B():
    print("\n===== B. 多约束联合（混合方向共享变量） =====")
    n = 100
    cons = []
    for _ in range(4):
        w = rng.integers(1, 11, size=n).astype(np.int64)
        W = int(w.sum())
        d = 'le' if rng.random() < 0.5 else 'ge'
        C = W // 2 if d == 'le' else W // 3 * 2
        cons.append((w, C, d))
    Q, offsets, ms, N = build_joint(n, cons)
    Cs = [c for (_, c, _) in cons]
    const = sum(c * c for c in Cs)
    tag = f"n={n}, r=4, y维数={ms}, 总变量={N}"

    # B1 联合矩阵一致性
    ok = True
    for _ in range(150):
        z = rng.integers(0, 2, size=N)
        e_mat = float(z @ Q @ z) + const
        e_exp = 0
        for (w, C, d), off, m in zip(cons, offsets, ms):
            sgn = 1 if d == 'le' else -1
            s = int(w @ z[:n]) + sgn * int(z[n + off:n + off + m].sum())
            e_exp += (s - C) ** 2
        if abs(e_mat - e_exp) > 1e-6:
            ok = False
            break
    report(f"B1 联合矩阵一致性 {tag}", ok)

    # B2 联合零能 == 联合可行（各 y 块独立构造最优）
    zero_ok, feas_cnt, infeas_cnt = True, 0, 0
    for _ in range(300):
        x = rng.integers(0, 2, size=n)
        total, allfeas = 0, True
        zy = np.zeros(N - n, dtype=np.int64)
        for (w, C, d), off, m in zip(cons, offsets, ms):
            s_x = int(w @ x)
            feas = (s_x <= C) if d == 'le' else (s_x >= C)
            ycnt = optimal_ycount(w, C, d, x)
            zy[off:off + ycnt] = 1
            total += expr_value(w, C, d, x, ycnt)
            allfeas &= feas
        z = np.concatenate([x, zy])
        e_mat = float(z @ Q @ z) + const
        if abs(e_mat - total) > 1e-6:
            zero_ok = False
        if allfeas:
            feas_cnt += 1
            if total != 0:
                zero_ok = False
        else:
            infeas_cnt += 1
            if total == 0:
                zero_ok = False
    report(f"B2 联合零能==联合可行 {tag}", zero_ok, f"联合可行{feas_cnt}/不可行{infeas_cnt}")

# ================================================================ C 多维变量矩阵
def check_C():
    print("\n===== C. 多维变量矩阵 x in {0,1}^{n×k} =====")
    nrow, ncol = 12, 5
    v = rng.integers(1, 10, size=(nrow, ncol)).astype(np.int64)   # 列权重
    Ccol = (v.sum(axis=0) // 2).astype(np.int64)
    n_x = nrow * ncol

    cons = []
    # 行约束：每行至多选 1（C=1，一元松弛 m=1）
    for i in range(nrow):
        w = np.zeros(n_x, dtype=np.int64)
        w[i * ncol:(i + 1) * ncol] = 1
        cons.append((w, 1, 'le'))
    # 列容量：sum_i v[i,j] x[i,j] <= C_j（展平下标 i*ncol+j）
    for j in range(ncol):
        w = np.zeros(n_x, dtype=np.int64)
        w[np.arange(nrow) * ncol + j] = v[:, j]
        cons.append((w, int(Ccol[j]), 'le'))

    Q, offsets, ms, N = build_joint(n_x, cons)
    const = sum(c * c for (_, c, _) in cons)

    def feas_and_penalty(X):
        """直接判定可行性 + 解析最小总罚项"""
        rowsum = X.sum(axis=1)
        colw = (v * X).sum(axis=0)
        feas = bool((rowsum <= 1).all() and (colw <= Ccol).all())
        total = 0
        for i in range(nrow):
            total += max(0, int(rowsum[i]) - 1) ** 2
        for j in range(ncol):
            total += max(0, int(colw[j]) - Ccol[j]) ** 2
        return feas, total

    # C1 矩阵一致性
    ok = True
    for _ in range(100):
        z = rng.integers(0, 2, size=N)
        e_mat = float(z @ Q @ z) + const
        e_exp = 0
        for (w, C, d), off, m in zip(cons, offsets, ms):
            sgn = 1 if d == 'le' else -1
            e_exp += (int(w @ z[:n_x]) + sgn * int(z[n_x + off:n_x + off + m].sum()) - C) ** 2
        if abs(e_mat - e_exp) > 1e-6:
            ok = False
            break
    report(f"C1 联合矩阵一致性 (nrow={nrow},ncol={ncol},约束数={len(cons)},总变量={N})", ok)

    # C2 零能 == 可行（随机 X + 构造可行 X）
    zero_ok = True
    n_feas = 0
    samples = []
    for _ in range(300):                       # 随机（大多不可行）
        samples.append(rng.integers(0, 2, size=(nrow, ncol)))
    for _ in range(100):                       # 构造可行：每行至多随机选一列
        X = np.zeros((nrow, ncol), dtype=np.int64)
        for i in range(nrow):
            if rng.random() < 0.7:
                X[i, rng.integers(0, ncol)] = 1
        samples.append(X)
    for X in samples:
        feas, total = feas_and_penalty(X)
        if feas:
            n_feas += 1
        # 构造各约束最优 y
        zy = np.zeros(N - n_x, dtype=np.int64)
        for (w, C, d), off, m in zip(cons, offsets, ms):
            ycnt = optimal_ycount(w, C, d, X.reshape(-1))
            zy[off:off + ycnt] = 1
        z = np.concatenate([X.reshape(-1), zy])
        e_mat = float(z @ Q @ z) + const
        if abs(e_mat - total) > 1e-6 or (e_mat == 0) != feas:
            zero_ok = False
    report(f"C2 零能==可行（多维矩阵）", zero_ok, f"可行样本{n_feas}/{len(samples)}")

# ================================================================ D SA 实战（背包）
def check_D():
    print("\n===== D. SA 实战：n=60 加权背包 vs DP 精确解 =====")
    n = 60
    w = rng.integers(1, 31, size=n).astype(np.int64)
    val = rng.integers(1, 101, size=n).astype(np.int64)
    W = int(w.sum()); C = W // 2
    P = int(val.max()) + 1                      # 罚权 > 单变量最大边际收益

    # DP 精确解
    dp = np.zeros(C + 1, dtype=np.int64)
    for i in range(n):
        wi, vi = int(w[i]), int(val[i])
        dp[wi:] = np.maximum(dp[wi:], dp[:-wi] + vi)
    opt = int(dp[C])

    # QUBO:  min  -sum val_i x_i + P*(w·x + |y| - C)^2
    Q, _, ms, N = build_joint(n, [(w, C, 'le')])
    Q = Q * P
    Q[np.arange(n), np.arange(n)] -= val        # 目标线性项
    tag = f"n={n}, C={C}, y维数={ms[0]}, 总变量={N}, P={P}, DP最优={opt}"

    def sa_run(seed, iters=600_000, T0=3e4, T1=0.1, z0=None):
        r = np.random.default_rng(seed)
        z = z0.copy() if z0 is not None else np.zeros(N, dtype=np.int64)
        g = Q @ z
        E = float(z @ g)
        best_E, best_z = E, z.copy()
        for t in range(iters):
            T = T0 * (T1 / T0) ** (t / iters)
            k = int(r.integers(N))
            d = 1 - 2 * z[k]
            delta = Q[k, k] + 2 * d * g[k]
            if delta <= 0 or r.random() < np.exp(-delta / T):
                z[k] += d
                g += d * Q[:, k]
                E += delta
                if E < best_E:
                    best_E, best_z = E, z.copy()
        return best_z, best_E

    def greedy_init():
        """价值密度贪心可行解，y 补齐到零能态"""
        order = np.argsort(-(val / w))
        x = np.zeros(N, dtype=np.int64)
        load = 0
        for i in order:
            if load + int(w[i]) <= C:
                x[i] = 1
                load += int(w[i])
        y = np.zeros(N, dtype=np.int64)
        y[n:n + (C - load)] = 1
        return x + y

    # D1/D2 朴素基线：全零初始化 + 默认温度
    best_val, feasible = -1, False
    for seed in [1, 2, 3]:
        z, _ = sa_run(seed)
        x = z[:n]
        if int(w @ x) <= C:
            feasible = True
            best_val = max(best_val, int(val @ x))
    report(f"D1 朴素SA找到可行解 {tag}", feasible, f"最好值={best_val}")
    print(f"      [INFO] 朴素SA与DP的gap={opt - best_val}（谱宽O(C^2)导致，见下）")

    # D3 改进版完整QUBO SA：贪心零能初始化 + 高温起步慢冷却
    best_val3 = -1
    z0 = greedy_init()
    for seed in [1, 2, 3]:
        z, _ = sa_run(seed, iters=1_200_000, T0=2e5, T1=0.01, z0=z0)
        x = z[:n]
        if int(w @ x) <= C:
            best_val3 = max(best_val3, int(val @ x))
    report(f"D3 改进SA(完整QUBO, 贪心零能初值) {tag}", best_val3 == opt,
           f"SA={best_val3}, gap={opt - best_val3}")

    # D4 x空间SA + 解析罚项（一元松弛 min_y 有闭式 max(0,.)^2，y 可整体消去）
    def sa_xspace(seed, iters=400_000):
        r = np.random.default_rng(seed)

        def energy_x(x):
            load = int(w @ x)
            return -int(val @ x) + P * max(0, load - C) ** 2

        x = (greedy_init()[:n]).copy()
        E = energy_x(x)
        best_E, best_x = E, x.copy()
        T0x, T1x = 5e3, 0.01
        for t in range(iters):
            T = T0x * (T1x / T0x) ** (t / iters)
            k = int(r.integers(n))
            x[k] ^= 1
            E2 = energy_x(x)
            if E2 - E <= 0 or r.random() < np.exp(-(E2 - E) / T):
                E = E2
                if E < best_E:
                    best_E, best_x = E, x.copy()
            else:
                x[k] ^= 1
        return best_x, best_E

    best_val4 = -1
    for seed in [1, 2, 3]:
        x, _ = sa_xspace(seed)
        if int(w @ x) <= C:
            best_val4 = max(best_val4, int(val @ x))
    report(f"D4 x空间SA+解析罚(min_y闭式消元) {tag}", best_val4 == opt,
           f"SA={best_val4}, gap={opt - best_val4}")

# ================================================================ 主流程
if __name__ == '__main__':
    t0 = __import__('time').time()
    check_A()
    check_B()
    check_C()
    check_D()
    print(f"\n===== 总计: {len(PASS)} PASS / {len(FAIL)} FAIL, 耗时 {__import__('time').time()-t0:.1f}s =====")
    if FAIL:
        print("失败项:", FAIL)
        raise SystemExit(1)
