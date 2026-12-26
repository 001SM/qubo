# -*- coding: utf-8 -*-
"""
HUBO 求解器：经典可靠算法（分块穷举）+ 经典单点 SA
=================================================
  E(x) = const + Σ_{k∈terms} coef_k · Π_{i∈k} x_i

  1) hubo_energy        : 单点评估（调试/校验用）
  2) brute_hubo         : numpy 分块穷举（精确全局最优）。项评估用
     "前缀记忆化"：支撑集 (i1<i2<...<ik) 的值 = 前缀 (i1..i_{k-1}) 的值
     AND 第 ik 列，共享前缀只算一次；支持 per_block 回调（verify_hubo 用它
     做逐点罚项性质检查）。
  3) sa_hubo            : 经典单点 Metropolis SA + 几何冷却 + 多次重启，
     高阶 ΔE 增量（只扫含翻转变量的项）。作为"现有经典算法"基准。
"""
from __future__ import annotations

import numpy as np


# ══════════════════════════════════════════════════════════════
# 评估
# ══════════════════════════════════════════════════════════════

def hubo_energy(terms, const, x):
    e = const
    for k, c in terms.items():
        p = 1
        for i in k:
            if not x[i]:
                p = 0
                break
        e += c * p
    return e


def build_adj(terms, n_total):
    """adj[i] = [(term_key, coef)]，i 出现的项（SA 增量用）"""
    adj = [[] for _ in range(n_total)]
    for k, c in terms.items():
        for i in k:
            adj[i].append((k, c))
    return adj


# ══════════════════════════════════════════════════════════════
# 分块穷举（精确）
# ══════════════════════════════════════════════════════════════

def _eval_block(terms, X, const):
    """X: (B, n) uint8 的 0/1 矩阵 → (B,) 能量。前缀记忆化 AND。"""
    B = X.shape[0]
    E = np.full(B, const, dtype=np.float64)
    cache = {}          # support-tuple -> bool 数组

    def node_val(sup):
        v = cache.get(sup)
        if v is not None:
            return v
        if len(sup) == 1:
            v = X[:, sup[0]].astype(bool)
        else:
            v = np.logical_and(node_val(sup[:-1]), X[:, sup[-1]])
        cache[sup] = v
        return v

    for k, c in sorted(terms.items()):
        if c == 0.0:
            continue
        E += c * node_val(k)
    return E


def brute_hubo(terms, const, n_total, limit=22, block=1 << 16,
               per_block=None):
    """
    穷举全部 2^n_total 个赋值，返回
      (best_bits(tuple), best_E, diag)
    per_block(X, E)：每块回调（X 为 uint8 (B,n)，E 为 (B,)），
    可用于逐点检查（verify_hubo.py）。
    """
    if n_total > limit:
        return None, None, dict(skipped=n_total)
    N = 1 << n_total
    best_e = None
    best_idx = -1
    tE = None
    for lo in range(0, N, block):
        hi = min(lo + block, N)
        idx = np.arange(lo, hi, dtype=np.uint64)
        X = np.empty((hi - lo, n_total), dtype=np.uint8)
        for i in range(n_total):
            X[:, i] = ((idx >> i) & 1).astype(np.uint8)
        E = _eval_block(terms, X, const)
        if per_block is not None:
            per_block(X, E)
        j = int(np.argmin(E))
        if best_e is None or E[j] < best_e - 1e-9:
            best_e = float(E[j])
            best_idx = lo + j
        tE = E
    bits = tuple((best_idx >> i) & 1 for i in range(n_total))
    return bits, best_e, dict(n_enum=N)


# ══════════════════════════════════════════════════════════════
# 经典单点 SA（Metropolis + 几何冷却 + 重启）
# ══════════════════════════════════════════════════════════════

def sa_hubo(terms, const, n_total, budget_s=5.0, seed=42,
            T0=None, T1=1e-3, n_markov=200, restarts=4):
    """
    经典可靠的单点模拟退火（对照组）：
      · Metropolis 接受准则，几何冷却（对数插值 T0 → T1，每条链等分）
      · budget 内做 restarts 次重启取最优
    T0 默认 = 平均 |coef|（无量纲自动标定）。
    返回 (best_x(np.int8 数组), best_E, n_flips)
    """
    import time as _time
    rng = np.random.RandomState(seed)
    adj = build_adj(terms, n_total)
    cs = [abs(c) for c in terms.values()]
    if T0 is None:
        T0 = max(float(np.mean(cs)) if cs else 1.0, 1.0)
    t_end = _time.time() + budget_s
    per_restart = budget_s / max(restarts, 1)
    best_x, best_E = None, None
    n_flips_total = 0
    for _rs in range(restarts):
        t_rs = _time.time()
        x = (rng.rand(n_total) < 0.5).astype(np.int8)
        E = hubo_energy(terms, const, x)
        bx, bE = x.copy(), E
        steps = n_markov * max(n_total, 1)
        for step in range(steps):
            if (step & 63) == 0 and _time.time() - t_rs > per_restart:
                break
            T = T0 * (T1 / T0) ** (step / max(steps - 1, 1))
            i = int(rng.randint(n_total))
            xi = int(x[i])
            # ΔE = (1-2x_i) · Σ_{k∋i} coef_k·Π_{j∈k,j≠i} x_j
            g = 0.0
            for k, c in adj[i]:
                p = 1
                for j in k:
                    if j == i:
                        continue
                    if not x[j]:
                        p = 0
                        break
                if p:
                    g += c
            dE = (1 - 2 * xi) * g
            if dE <= 0.0 or rng.rand() < np.exp(-dE / max(T, 1e-300)):
                x[i] = 1 - xi
                E += dE
                n_flips_total += 1
                if E < bE - 1e-12:
                    bE = E
                    bx = x.copy()
        if best_E is None or bE < best_E - 1e-12:
            best_E = bE
            best_x = bx.astype(np.int8)
        if _time.time() > t_end:
            break
    return best_x, best_E, n_flips_total
