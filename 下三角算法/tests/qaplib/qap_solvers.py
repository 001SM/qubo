# -*- coding: utf-8 -*-
"""
QAP 结构感知经典求解器（排列多面体上的局部搜索）
=================================================
背景（2026-09-27 诊断）：通用 HUBO 求解器（随机点起步 + 单点翻转）在本套
one-hot 罚项编码上**进不了可行域** —— 单点翻转要改变"设施→位置"的指派，
必须穿过 Σx=0 / Σx=2 的不可行中间态；λ 一大罚项就压过目标，实测 17 实例
可行率仅 5%。因此按 QAP 的标准做法，把邻域限制在可行排列多面体上：

  · 状态 = 排列 π；对应 x：x[i*n+π(i)] = 1，松弛位恒 0 ⇒ 罚项恒 0
  · 邻域 = swap（交换两个设施的指派）
  · **能量口径与 HUBO 完全一致**：E = obj(π) = Σ_{a,b} A_ab·B[π(a),π(b)]
    （可行点上 HUBO 的罚项为 0；qap_bench 会用 HuboModel.energy 复核）

swap 增量（对一般 A、B，O(n)/次，整轮扫描 O(n²) 矩阵化）：
  M[x,y] = B[π(x), π(y)]，obj = Σ A∘M
  交换指标 a,b 后 row a←row b、col a←col b，四个边界的重复计数要扣除：
    Δ = P1 + P2 + P3 + P4 − corners
    P1 = U[a,b] − diagR[a]          U = A @ Mᵀ
    P2 = U[b,a] − diagR[b]          diagR[x] = Σ_y A[x,y]·M[x,y]
    P3 = V[a,b] − diagC[a]          V = Aᵀ @ M
    P4 = V[b,a] − diagC[b]          diagC[y] = Σ_x A[x,y]·M[x,y]
    corners = (A[a,a]−A[b,b])(M[b,b]−M[a,a]) + (A[a,b]−A[b,a])(M[b,a]−M[a,b])

四个求解器与 hubo_classic 的四件套一一对应（greedy/sa/tabu/ils），
便于"通用 HUBO 求解器 vs 结构感知求解器"的对照实验。
"""
from __future__ import annotations

import time

import numpy as np


# ══════════════════════════════════════════════════════════════
# 状态：π + 增量矩阵
# ══════════════════════════════════════════════════════════════

class PermState:
    """当前排列 π、M（obj 矩阵）与全 swap 增量矩阵 D"""

    __slots__ = ("A", "B", "n", "pi", "M", "obj")

    def __init__(self, A, B, pi):
        self.A = A
        self.B = B
        self.n = len(pi)
        self.pi = np.asarray(pi, dtype=np.int64).copy()
        self._rebuild()

    def _rebuild(self):
        self.M = self.B[np.ix_(self.pi, self.pi)]
        self.obj = float((self.A * self.M).sum())

    def delta_all(self):
        """
        n×n 的 swap 增量矩阵 D（D[a,b] = 交换 a,b 的 Δobj），O(n³) 矩阵化。
        逐项枚举"行 a/b + 列 a/b"上的改动，4 个角块被重复计数，
        修正式恰为 G∘W：
            G[a,b] = M[a,a]-M[a,b]-M[b,a]+M[b,b]   （M 角块的二阶差分）
            W[a,b] = A[a,a]-A[a,b]-A[b,a]+A[b,b]
        （对一般非对称 A、B 均成立，已用随机矩阵逐对穷举校验到 1e-9）
        """
        A, M = self.A, self.M
        U = A @ M.T                     # U[a,b] = Σ_y A[a,y]·M[b,y]
        V = A.T @ M                     # V[a,b] = Σ_x A[x,a]·M[x,b]
        AM = A * M
        diagR = AM.sum(axis=1)
        diagC = AM.sum(axis=0)
        D = (U + U.T) - diagR[:, None] - diagR[None, :] \
            + (V + V.T) - diagC[:, None] - diagC[None, :]
        G = np.diag(M)[:, None] + np.diag(M)[None, :] - M - M.T
        W = np.diag(A)[:, None] + np.diag(A)[None, :] - A - A.T
        D += G * W
        np.fill_diagonal(D, 0.0)
        return D

    def swap(self, a, b):
        """执行 swap 并维护 M/obj（O(n²)）"""
        self.pi[a], self.pi[b] = self.pi[b], self.pi[a]
        M = self.M
        M[[a, b], :] = M[[b, a], :]
        M[:, [a, b]] = M[:, [b, a]]
        self.obj = float((self.A * M).sum())

    def copy(self):
        s = PermState.__new__(PermState)
        s.A, s.B, s.n = self.A, self.B, self.n
        s.pi = self.pi.copy()
        s.M = self.M.copy()
        s.obj = self.obj
        return s

    def load(self, other):
        self.pi[:] = other.pi
        self.M[:] = other.M
        self.obj = other.obj


def pi_to_x(pi, n_total):
    n = len(pi)
    x = np.zeros(n_total, dtype=np.int8)
    x[np.arange(n) * n + pi] = 1
    return x


def _pair_list(n, rng):
    a = int(rng.randint(n))
    b = int(rng.randint(n - 1))
    if b >= a:
        b += 1
    return a, b


# ══════════════════════════════════════════════════════════════
# 四个求解器（接口与 hubo_classic.SOLVER_FN 一致：
#   fn(m, budget_s, seed, ctx) → dict(best_x, best_E, trace, n_restart, n_flip)
#   ctx = dict(n=n, n_total=..., A=A, B=B)
# ══════════════════════════════════════════════════════════════

def _descend(s: PermState, budget_t0, budget_s, n_flip):
    """最速下降：反复取全 swap 邻域最优，直至无改进"""
    while True:
        D = s.delta_all()
        idx = int(np.argmin(D))
        a, b = divmod(idx, s.n)
        if D[a, b] >= -1e-12:
            return n_flip, False
        s.swap(a, b)
        n_flip += 1
        if (n_flip & 15) == 0 and time.time() - budget_t0 > budget_s:
            return n_flip, True


def solve_perm_greedy(m, budget_s, seed, ctx):
    """随机多起点最速下降（swap 邻域，best-improvement）"""
    rng = np.random.RandomState(seed)
    n, A, B = ctx["n"], ctx["A"], ctx["B"]
    t0 = time.time()
    best_pi, best_obj = None, np.inf
    tr = []
    n_restart = n_flip = 0
    while True:
        s = PermState(A, B, rng.permutation(n))
        n_flip, timeout = _descend(s, t0, budget_s, n_flip)
        n_restart += 1
        if s.obj < best_obj - 1e-12:
            best_obj = float(s.obj)
            best_pi = s.pi.copy()
            tr.append((round(time.time() - t0, 2), best_obj))
        if timeout or time.time() - t0 > budget_s:
            break
    return dict(best_x=pi_to_x(best_pi, ctx["n_total"]), best_E=best_obj,
                trace=tr, n_restart=n_restart, n_flip=n_flip, best_perm=best_pi)


def solve_perm_sa(m, budget_s, seed, ctx):
    """排列空间 SA：随机 swap 提议 + Metropolis + 几何冷却 + 预算内重启"""
    rng = np.random.RandomState(seed)
    n, A, B = ctx["n"], ctx["A"], ctx["B"]
    t0 = time.time()
    # T0 标定：随机排列上采 200 个 swap 的 |Δ| 均值
    s0 = PermState(A, B, rng.permutation(n))
    D0 = s0.delta_all()
    iu = np.triu_indices(n, 1)
    T0 = max(float(np.mean(np.abs(D0[iu]))) * 2.0, 1e-9)
    T1 = max(T0 * 1e-4, 1e-9)
    chain = max(2000, 40 * n * n)
    best_pi, best_obj = None, np.inf
    tr = []
    n_restart = n_flip = 0
    while time.time() - t0 < budget_s:
        s = PermState(A, B, rng.permutation(n))
        cur_best_pi, cur_best = s.pi.copy(), s.obj
        for step in range(chain):
            if (step & 255) == 0 and time.time() - t0 > budget_s:
                break
            T = T0 * (T1 / T0) ** (step / max(chain - 1, 1))
            a, b = _pair_list(n, rng)
            d = _one_delta(s, a, b)
            if d <= 0.0 or rng.rand() < np.exp(-d / T):
                s.swap(a, b)
                n_flip += 1
                if s.obj < cur_best - 1e-12:
                    cur_best = float(s.obj)
                    cur_best_pi = s.pi.copy()
        n_restart += 1
        if cur_best < best_obj - 1e-12:
            best_obj = cur_best
            best_pi = cur_best_pi
            tr.append((round(time.time() - t0, 2), best_obj))
    return dict(best_x=pi_to_x(best_pi, ctx["n_total"]), best_E=best_obj,
                trace=tr, n_restart=n_restart, n_flip=n_flip, best_perm=best_pi)


def _one_delta(s: PermState, a, b):
    """单个 swap 的 Δobj（O(n)，与 delta_all 同一公式）"""
    A, M = s.A, s.M
    d = float(A[a] @ M[b] - A[a] @ M[a])              # U[a,b] - diagR[a]
    d += float(A[b] @ M[a] - A[b] @ M[b])             # U[b,a] - diagR[b]
    d += float(A[:, a] @ M[:, b] - A[:, a] @ M[:, a])  # V[a,b] - diagC[a]
    d += float(A[:, b] @ M[:, a] - A[:, b] @ M[:, b])  # V[b,a] - diagC[b]
    d += (M[a, a] - M[a, b] - M[b, a] + M[b, b]) * \
        (A[a, a] - A[a, b] - A[b, a] + A[b, b])       # G·W 角块修正
    return d


def solve_perm_tabu(m, budget_s, seed, ctx, tenure_frac=0.15):
    """禁忌搜索：swap 邻域全扫描取最佳非禁忌移动 + 停滞重启 + 精英 aspiration"""
    rng = np.random.RandomState(seed)
    n, A, B = ctx["n"], ctx["A"], ctx["B"]
    t0 = time.time()
    tenure = max(4, int(n * tenure_frac * n))
    best_pi, best_obj = None, np.inf
    tr = []
    n_restart = n_flip = 0
    while time.time() - t0 < budget_s:
        s = PermState(A, B, rng.permutation(n))
        tabu = np.zeros((n, n), dtype=np.int64)
        clock = 0
        stag = 0
        while time.time() - t0 < budget_s:
            D = s.delta_all()
            allowed = (tabu <= clock) | (s.obj + D < best_obj - 1e-12)
            da = np.where(allowed, D, np.inf)
            idx = int(np.argmin(da))
            a, b = divmod(idx, n)
            if a == b or not np.isfinite(da[a, b]):
                break
            s.swap(a, b)
            clock += 1
            n_flip += 1
            tabu[a, b] = tabu[b, a] = clock + tenure + \
                int(rng.randint(-tenure // 4, tenure // 4 + 1))
            if s.obj < best_obj - 1e-12:
                best_obj = float(s.obj)
                best_pi = s.pi.copy()
                tr.append((round(time.time() - t0, 2), best_obj))
                stag = 0
            else:
                stag += 1
            if stag > 20 * n:                      # 停滞重启
                break
        n_restart += 1
    return dict(best_x=pi_to_x(best_pi, ctx["n_total"]), best_E=best_obj,
                trace=tr, n_restart=n_restart, n_flip=n_flip, best_perm=best_pi)


def solve_perm_ils(m, budget_s, seed, ctx):
    """迭代局部搜索：下降 + k 次随机 swap 扰动（失败加码），只接受更优"""
    rng = np.random.RandomState(seed)
    n, A, B = ctx["n"], ctx["A"], ctx["B"]
    t0 = time.time()
    s = PermState(A, B, rng.permutation(n))
    n_flip = 0
    n_flip, _ = _descend(s, t0, budget_s, n_flip)
    best_obj = float(s.obj)
    best_pi = s.pi.copy()
    tr = [(round(time.time() - t0, 2), best_obj)]
    k = max(1, n // 8)
    n_restart = 0
    while time.time() - t0 < budget_s:
        y = s.copy()
        for _ in range(k):
            a, b = _pair_list(n, rng)
            y.swap(a, b)
        n_flip += k
        n_flip, _ = _descend(y, t0, budget_s, n_flip)
        if y.obj < best_obj - 1e-12:
            best_obj = float(y.obj)
            best_pi = y.pi.copy()
            s.load(y)
            tr.append((round(time.time() - t0, 2), best_obj))
            k = max(1, n // 8)
        else:
            k += max(1, n // 16)
            if k > n // 2:                         # 彻底重启
                s = PermState(A, B, rng.permutation(n))
                n_flip, _ = _descend(s, t0, budget_s, n_flip)
                if s.obj < best_obj - 1e-12:
                    best_obj = float(s.obj)
                    best_pi = s.pi.copy()
                    tr.append((round(time.time() - t0, 2), best_obj))
                k = max(1, n // 8)
                n_restart += 1
    return dict(best_x=pi_to_x(best_pi, ctx["n_total"]), best_E=best_obj,
                trace=tr, n_restart=n_restart, n_flip=n_flip, best_perm=best_pi)


QAP_SOLVER_FN = dict(greedy=solve_perm_greedy, sa=solve_perm_sa,
                     tabu=solve_perm_tabu, ils=solve_perm_ils)
