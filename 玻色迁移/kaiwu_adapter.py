# -*- coding: utf-8 -*-
"""
下三角算法 QUBO/HUBO 输出 → Kaiwu(开物) SDK 适配层。

输入约定（与 hybrid_build / qubo_build / hubo_build 的返回 dict 对齐）：
  QUBO: {"h": 1D np.ndarray, "Q": scipy csr（上三角）, "const": float, "n_total": int}
  HUBO: {"terms": {tuple_of_varidx: coef}, "const": float, "n_total": int}

纯 numpy 的转换（qubo_full_matrix / qubo_to_ising）不 import kaiwu，可独立单测；
用到 kaiwu 的函数惰性 import。
"""
from __future__ import annotations

import numpy as np


# ───────────────────────── 纯 numpy：矩阵/Ising 转换 ─────────────────────────

def qubo_full_matrix(q):
    """h + Q（scipy 稀疏 或 numpy 稠密，上三角或对称）→ 完整对称稠密 QUBO 矩阵（diag=h）。"""
    n = int(q["n_total"])
    h = np.asarray(q["h"], dtype=float)
    Q = q["Q"]
    if hasattr(Q, "tocoo"):          # scipy 稀疏
        Q = Q.tocoo()
        M = np.zeros((n, n), dtype=float)
        for i, j, v in zip(Q.row, Q.col, Q.data):
            M[i, j] += v
            if i != j:
                M[j, i] += v
    else:                            # numpy 稠密
        M = np.asarray(Q, dtype=float).copy()
        M = M + M.T - np.diag(np.diag(M))   # 对称化
    if n:
        M[np.arange(n), np.arange(n)] = h[:n]
    return M


def qubo_to_ising(q):
    """QUBO(x∈{0,1}) → Ising(s∈{±1})，s = 2x - 1。

    返回 (J, hh, offset)：
      J  : 对称二次项矩阵（对角为 0）
      hh : 线性场
      offset : 常数偏移（含 q["const"]）
    """
    n = int(q["n_total"])
    M = qubo_full_matrix(q)
    diag = np.diag(M).copy()
    J = M / 4.0
    np.fill_diagonal(J, 0.0)
    hh = diag / 2.0 + (M.sum(axis=1) - diag) / 4.0
    offset = diag.sum() / 2.0 + (M.sum() - diag.sum()) / 8.0 + float(q.get("const", 0.0))
    return J, hh, offset


def ising_energy(J, hh, offset, s):
    """s ∈ {±1} 的 Ising 能量（用于对照 Kaiwu 返回值）。"""
    s = np.asarray(s, dtype=float)
    return float(0.5 * s @ J @ s + hh @ s + offset)


def qubo_energy(q, x):
    """x ∈ {0,1} 的 QUBO 能量（含 const），用于对照。

    约定：E = x^T U x + const，U 为上三角（diag=h、上三角=Q），每对耦合只计一次。
    """
    n = int(q["n_total"])
    x = np.asarray(x, dtype=float)[:n]
    U = np.triu(qubo_full_matrix(q))
    return float(x @ U @ x + q.get("const", 0.0))


# ───────────────────────── Kaiwu 相关（惰性 import） ─────────────────────────

def _kaiwu():
    import kaiwu as kw
    return kw


def to_kaiwu_qubo_model(q):
    """QUBO dict → Kaiwu QuboModel（上三角约定）。"""
    kw = _kaiwu()
    M = qubo_full_matrix(q)
    return kw.core.qubo_matrix_to_qubo_model(np.triu(M))


def solve_qubo_classical(q, method="sa", **kwarg):
    """用 Kaiwu 经典求解器解 QUBO，返回 (x 向量 0/1, 目标值)。

    method: "sa" / "tabu" / "brute"
    """
    kw = _kaiwu()
    model = to_kaiwu_qubo_model(q)
    if method == "sa":
        opt = kw.classical.SimulatedAnnealingOptimizer(
            initial_temperature=kwarg.get("initial_temperature", 100),
            alpha=kwarg.get("alpha", 0.99),
            cutoff_temperature=kwarg.get("cutoff_temperature", 0.001),
            iterations_per_t=kwarg.get("iterations_per_t", 10),
            size_limit=kwarg.get("size_limit", 10),
        )
        sol, obj = opt.solve_qubo(model)
    else:
        raise NotImplementedError("method=%s 尚未封装（见 kw.classical 实际 API）" % method)
    return np.asarray(sol, dtype=int), float(obj)


def init_license_from_env():
    """从环境变量 KAIWU_USER_ID / KAIWU_SDK_CODE 初始化 license。

    Kaiwu（Enterprise 1.4.4）连经典求解器 solve 也会校验 license，首次需
    kw.license.init(user_id, sdk_code)。返回是否成功拿到并初始化。
    """
    import os
    kw = _kaiwu()
    uid = os.environ.get("KAIWU_USER_ID", "")
    code = os.environ.get("KAIWU_SDK_CODE", "")
    if uid and code:
        kw.license.init(user_id=uid, sdk_code=code)
        return True
    return False


def submit_cim_qubo(q, task_name="qubo_migrate", wait=True, task_mode=None):
    """提交真机（CIM）。需要先 kw.license.init(user_id, sdk_code) 并设 checkpoint 目录。

    返回 (solution, objective)；wait=False 时未完成会返回 (None, None)。
    """
    kw = _kaiwu()
    kw.common.CheckpointManager.save_dir = "checkpoints"
    model = to_kaiwu_qubo_model(q)
    kmode = task_mode if task_mode is not None else kw.cim.TaskMode.OPTIMIZATION
    opt = kw.cim.CIMOptimizer(task_name=task_name, wait=wait, task_mode=kmode)
    return opt.solve_qubo(model)
