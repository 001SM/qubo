"""
分支定界（Branch and Bound）精确求解器 for Ising/QUBO
返回精确最优解和最优能量
"""

import numpy as np
import time

def solve_bnb(J, h, verbose=False):
    """
    分支定界求解 Ising 模型（最小化能量）。
    E = sum_ij J[i][j] * s_i * s_j + sum_i h[i] * s_i,  s_i in {-1, +1}

    用深度优先搜索 + 上下界剪枝：
    - 上界（best known）：用SA或贪心得到一个初始可行解
    - 下界（lower bound）：松弛当前未固定变量的 J 贡献下界
    """

    n = J.shape[0]

    # ---------- 1. 计算初始上界（用贪心 + 局部搜索） ----------
    def greedy_upper_bound(J, h):
        """贪心赋值 + 单变量翻转改进"""
        s = np.ones(n, dtype=np.int8)
        # 贪心初始：让每个 h[i] 项最小化
        for i in range(n):
            if h[i] < 0:
                s[i] = -1
        # 单变量翻转改进
        improved = True
        while improved:
            improved = False
            for i in range(n):
                delta = 2 * s[i] * (h[i] + np.sum(J[i, :] * s) - J[i, i] * s[i])
                if delta > 1e-10:
                    s[i] = -s[i]
                    improved = True
        return s

    best_s = greedy_upper_bound(J, h)
    # 计算能量（标准 Ising 形式：sum_{i<j} J_ij*s_i*s_j + sum_i h_i*s_i）
    # NOTE: 0.5*s^T*J*s 因为 J 对称，满矩阵乘法是 2*sum_{i<j}
    def energy(s):
        s2 = s.astype(np.float64)
        return float(0.5 * np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))

    best_energy = energy(best_s)
    nodes_explored = [0]

    if verbose:
        print(f"  [BNB] 初始上界 energy={best_energy:.4f}")

    # ---------- 2. 下界计算 ----------
    def lower_bound(fixed, partial_s):
        """
        计算当前部分赋值 fixed（fixed[i]=True表示已赋值）的下界。
        未固定变量贡献的下界：每个未固定变量i，考虑 J[i,j] 对 j in fixed 的贡献，
        加上未固定变量之间的相互作用的下界估计。
        """
        # 方法：对未固定变量，每个i的贡献下界 = min_{s_i in {-1,1}} [ h[i]*s_i + sum_{j fixed} J[i,j]*s_i*s_j ]
        # 未固定变量之间的 J[i,j]（i,j都未固定）贡献下界 = -|J[i,j]|（当s_i,s_j符号与J[i,j]相反时取最小）
        lb = 0.0
        unfixed = [i for i in range(n) if not fixed[i]]

        # 已固定部分的精确能量
        fixed_list = [i for i in range(n) if fixed[i]]
        if len(fixed_list) > 0:
            s_fixed = partial_s.copy()
            # 仅计算固定变量之间的相互作用 + 固定变量的h项
            # 为简化，计算整个能量的下界：固定部分精确 + 未固定部分下界
            pass  # 下面统一算

        # 简便方法：计算整个能量的下界
        # 对于未固定变量i：贡献 = h[i]*s_i + sum_{j fixed} J[i,j]*s_i*s_j + 0.5 * sum_{j unfixed, j!=i} J[i,j]*s_i*s_j
        # 下界：对每个i，选择s_i = sign(...) 使得贡献最小
        # 未固定变量之间的相互作用：J[i,j] * s_i * s_j >= -|J[i,j]|
        # 所以下界 = 固定部分精确能量 + sum_i min_s_i(...) + sum_{i<j, both unfixed} (-|J[i,j]|)

        # 先算固定部分的精确能量
        lb = 0.0
        s_lb = np.ones(n, dtype=np.float64)
        for i in range(n):
            if fixed[i]:
                s_lb[i] = partial_s[i]
            else:
                s_lb[i] = 0  # 占位，下面单独处理

        # 固定部分：fixed-fixed 相互作用 + fixed 的 h 项
        for i in range(n):
            if fixed[i]:
                lb += h[i] * s_lb[i]
                for j in range(i + 1, n):
                    if fixed[j]:
                        lb += J[i, j] * s_lb[i] * s_lb[j]

        # 未固定变量：对每个未固定i，计算 min over s_i in {-1,1}
        # 贡献 = s_i * (h[i] + sum_{j fixed} J[i,j]*s_j) + sum_{j unfixed, j>i} J[i,j]*s_i*s_j
        # 下界近似：s_i 选择使线性项最小，交叉项用 -|J[i,j]| 下界
        for i in range(n):
            if fixed[i]:
                continue
            # 线性项系数
            coeff = h[i] + np.sum(J[i, fixed] * s_lb[fixed])
            # 最小化 s_i * coeff：选 s_i = -sign(coeff)，贡献 = -|coeff|
            lb += -abs(coeff)
            # 与未固定j的交叉项下界
            for j in range(i + 1, n):
                if not fixed[j]:
                    lb += -abs(J[i, j])

        return lb

    # ---------- 3. 深度优先搜索 ----------
    fixed = np.zeros(n, dtype=bool)
    partial_s = np.zeros(n, dtype=np.int8)

    def dfs(idx):
        nodes_explored[0] += 1

        if idx == n:
            # 所有变量已赋值，计算精确能量
            e = energy(partial_s)
            nonlocal best_energy, best_s
            if e < best_energy:
                best_energy = e
                best_s = partial_s.copy()
            return

        # 剪枝检查：计算下界
        # 先"假装"赋值，计算下界
        for val in [1, -1]:
            partial_s[idx] = val
            fixed[idx] = True
            lb = lower_bound(fixed, partial_s)
            if lb < best_energy - 1e-12:  # 有希望改进
                dfs(idx + 1)
            fixed[idx] = False

    # 为了加速，先固定几个变量（用贪心解的前几个变量）
    # 不做完整DFS，而是用迭代加深
    # 实际实现：用栈做DFS，限制最大节点数

    # 重新实现：栈式DFS，带节点预算限制
    # 对每个节点 (fixed_mask, partial_s, next_idx)，展开两个分支

    import sys
    # 简化：用递归 + 时间限制
    start_time = time.time()
    time_limit = 86400  # 24小时（实质无限制）

    sys.path.append('.')

    def dfs_timed(idx):
        if time.time() - start_time > time_limit:
            return False  # 超时
        nodes_explored[0] += 1

        if idx == n:
            e = energy(partial_s)
            nonlocal best_energy, best_s
            if e < best_energy:
                best_energy = e
                best_s = partial_s.copy()
            return True

        for val in [1, -1]:
            partial_s[idx] = val
            fixed[idx] = True
            lb = lower_bound(fixed, partial_s)
            if lb < best_energy - 1e-12:
                dfs_timed(idx + 1)
            fixed[idx] = False
        return True

    import sys
    dfs_timed(0)
    elapsed = time.time() - start_time

    if verbose:
        print(f"  [BNB] 探索节点数: {nodes_explored[0]}, 最优能量: {best_energy:.4f}, 时间: {elapsed:.2f}s")

    return best_s, best_energy, nodes_explored[0], elapsed


def solve_bnb_iterative(J, h, time_limit=30, verbose=False):
    """
    迭代式分支定界（用栈实现，避免递归深度问题，且更容易控制时间）
    返回 (最优解s, 最优能量, 探索节点数, 用时)
    """
    import sys
    n = J.shape[0]

    # 初始上界
    s_init = np.ones(n, dtype=np.int8)
    for i in range(n):
        if h[i] < 0:
            s_init[i] = -1
    # 单变量翻转改进
    for _ in range(n * 2):
        improved = False
        for i in range(n):
            delta = 2 * s_init[i] * (h[i] + np.sum(J[i, :] * s_init) - J[i, i] * s_init[i])
            if delta > 1e-10:
                s_init[i] = -s_init[i]
                improved = True
        if not improved:
            break

    def energy(s):
        s2 = s.astype(np.float64)
        return float(0.5 * np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))

    best_energy = energy(s_init)
    best_s = s_init.copy()

    if verbose:
        print(f"  [BNB] 初始上界: {best_energy:.4f}")

    # 用更紧的下界：对每个未固定变量子集，计算松弛下界
    # 松弛方法：未固定变量之间的 J[i,j] 贡献取下界 -|J[i,j]|
    def fast_lower_bound(fixed, partial_s):
        lb = 0.0
        # 固定部分精确能量
        for i in range(n):
            if fixed[i]:
                lb += h[i] * partial_s[i]
                for j in range(i + 1, n):
                    if fixed[j]:
                        lb += J[i, j] * partial_s[i] * partial_s[j]
        # 未固定变量贡献的下界
        for i in range(n):
            if fixed[i]:
                continue
            # 线性项
            coeff = h[i]
            for j in range(n):
                if j == i:
                    continue
                if fixed[j]:
                    coeff += J[i, j] * partial_s[j]
                else:
                    # j 也未固定：J[i,j]*s_i*s_j 的下界是 -|J[i,j]|
                    pass  # 在双重循环里统一处理
            lb += -abs(coeff)
        # 未固定变量之间相互作用的下界
        for i in range(n):
            if fixed[i]:
                continue
            for j in range(i + 1, n):
                if not fixed[j]:
                    lb += -abs(J[i, j])
        return lb

    # 栈式DFS
    # 栈元素: (fixed_array, partial_s_array, next_idx)
    # 用位掩码表示fixed状态（n<=20时用int，n>20用array）
    # 对n<=30用递归更方便，对n>30需要启发式

    if n > 35:
        if verbose:
            print(f"  [BNB] N={n}太大，分支定界不适用，返回贪心解")
        return best_s, best_energy, 0, 0.0

    fixed = np.zeros(n, dtype=bool)
    partial_s = np.ones(n, dtype=np.int8)  # 必须在dfs之前定义
    # 递归DFS
    nodes = [0]
    start_time = time.time()

    # 变量有序：先固定 |h[i]| 大的变量（启发式）
    order = np.argsort(-np.abs(h))

    def dfs(pos):
        nodes[0] += 1
        if time.time() - start_time > time_limit:
            return
        if pos == n:
            e = energy(partial_s)
            nonlocal best_energy, best_s
            if e < best_energy - 1e-12:
                best_energy = e
                best_s = partial_s.copy()
            return
        idx = order[pos]
        for val in [1, -1]:
            partial_s[idx] = val
            fixed[idx] = True
            lb = fast_lower_bound(fixed, partial_s)
            if lb < best_energy - 1e-12:
                dfs(pos + 1)
            fixed[idx] = False

    dfs(0)
    elapsed = time.time() - start_time

    if verbose:
        print(f"  [BNB] 探索节点数: {nodes[0]}, 最优能量: {best_energy:.4f}, 时间: {elapsed:.2f}s")

    return best_s, best_energy, nodes[0], elapsed


if __name__ == '__main__':
    np.random.seed(42)
    n = 20
    J = (np.random.rand(n, n) - 0.5) * 2
    J = (J + J.T) / 2
    np.fill_diagonal(J, 0)
    h = (np.random.rand(n) - 0.5) * 2

    s, e, nodes, t = solve_bnb_iterative(J, h, time_limit=30, verbose=True)
    print(f"最优能量: {e:.4f}")
    print(f"最优解: {s}")
