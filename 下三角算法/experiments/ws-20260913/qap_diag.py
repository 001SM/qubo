# -*- coding: utf-8 -*-
"""
QAP→HUBO 诊断：判定「结果不可用」是编码/代码错，还是罚权 λ 标定错。

诊断项：
 ① E(官方最优排列) 是否 == 认证 OPT（编码正确性）
 ② E(全零) = 2n·λ，与 OPT 比
 ③ 从最优解「丢掉一个赋值」后的能量是否 <= E(最优) —— 若是，说明
    HUBO 的全局最优不可行，λ 根本不够（罚权问题，而非编码错）
 ④ 用「单设施目标贡献上界」重算 λ 后，③ 是否被修好
"""
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
sys.path.insert(0, r"D:\玻色\下三角算法\tests\qaplib")

from hubo_solver import hubo_energy                       # noqa: E402
from qap_hubo import (INSTANCES, QAP_DIR, build_qap_hubo,  # noqa: E402
                      parse_dat, parse_sln, qap_obj, x_of_perm)


def safe_lambda(A, B):
    """
    单设施被「整行丢掉」时目标最多损失多少 = M_i = Σ_k Σ_j Σ_l A_ik·B_jl。
    取 max_i M_i 作为 λ 的下界（严格地说还要覆盖位置列，取对称的较大者）。
    """
    n = A.shape[0]
    MA = np.abs(A).sum(axis=1)           # Σ_k |A_ik|
    SB = np.abs(B).sum()                 # Σ_j Σ_l |B_jl|
    MB = np.abs(B).sum(axis=0)           # Σ_l |B_jl|
    SA = np.abs(A).sum()
    return max(float((MA * SB).max()), float((SA * MB).max()))


def probe(name):
    opt = INSTANCES[name]
    n, A, B = parse_dat(os.path.join(QAP_DIR, name + ".dat"))
    sobj, perm = parse_sln(os.path.join(QAP_DIR, name + ".sln"))
    if abs(qap_obj(A, B, perm) - sobj) > 1e-6:
        perm = np.argsort(perm)
    hb = build_qap_hubo(A, B)
    lam0 = hb["lam"]
    x = x_of_perm(perm, hb["n_total"])
    E_opt = hubo_energy(hb["terms"], hb["const"], x)
    x0 = np.zeros(hb["n_total"], dtype=np.int8)
    E_zero = hubo_energy(hb["terms"], hb["const"], x0)

    # ③ 丢掉一个赋值（该设施行 → Σx=0；位置列也 → Σx=0，两行违约）
    worst = None
    for i in range(n):
        y = x.copy()
        y[i * n + perm[i]] = 0
        Ey = hubo_energy(hb["terms"], hb["const"], y)
        if worst is None or Ey < worst[1]:
            worst = (i, Ey)
    # ④ 丢掉一整个设施的两两交互：把整行全置 0
    worst_row = None
    for i in range(n):
        y = x.copy()
        for j in range(n):
            y[i * n + j] = 0
        Ey = hubo_energy(hb["terms"], hb["const"], y)
        if worst_row is None or Ey < worst_row[1]:
            worst_row = (i, Ey)

    lam_safe = safe_lambda(A, B)
    hb2 = build_qap_hubo(A, B, lam=lam_safe)
    x2 = x_of_perm(perm, hb2["n_total"])
    E_opt2 = hubo_energy(hb2["terms"], hb2["const"], x2)
    y = x2.copy()
    i = worst[0]
    y[i * n + perm[i]] = 0
    E_drop2 = hubo_energy(hb2["terms"], hb2["const"], y)

    print("%-8s n=%-3d OPT=%-10.6g λ_旧=%-12.6g E(最优)=%.8g (差=%.3g) | "
          "E(全零)=%.6g | 丢1个赋值 E=%.6g (%s) | 丢整行 E=%.6g (%s)"
          % (name, n, opt, lam0, E_opt, E_opt - opt, E_zero,
             worst[1], "低于最优!" if worst[1] < E_opt - 1e-6 else "ok",
             worst_row[1], "低于最优!" if worst_row[1] < E_opt - 1e-6 else "ok"))
    print("         λ_安全=%-12.6g (旧λ的 %.0f 倍) 重算后 E(最优)=%.8g "
          "丢1个赋值 E=%.8g (%s)"
          % (lam_safe, lam_safe / max(lam0, 1e-12), E_opt2, E_drop2,
             "仍低于最优!" if E_drop2 < E_opt2 - 1e-6 else "被修好"))


if __name__ == "__main__":
    for nm in ["nug12", "nug14", "nug15", "nug18", "nug20", "had20",
               "chr18a", "tai20a", "rou20", "scr20"]:
        probe(nm)
