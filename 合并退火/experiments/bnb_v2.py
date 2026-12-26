"""
分支定界 v2: 修正下界 + 特征值加速 + SA初始上界
E = 0.5 * s^T J s + h^T s  (标准 Ising)
"""
import numpy as np
import time

def solve_bnb_v2(J, h, time_limit=3600, init_s=None, verbose=True):
    """
    分支定界精确求解 Ising 模型。
    改进:
    1. 能量函数 = 0.5*s^T*J*s + h^T*s (标准 Ising, 下界一致)
    2. 特征值下界 (比 sum-|J| 紧很多)
    3. 变量按 |h[i]| 排序
    4. 可选外部初始上界 (SA解)
    5. 增量式固定部分能量计算
    """
    n = J.shape[0]
    
    def energy(s):
        s2 = s.astype(np.float64)
        return float(0.5 * np.dot(s2.T, np.dot(J, s2))) + float(np.dot(h, s2))
    
    # ---- 初始上界 ----
    if init_s is not None:
        best_s = init_s.copy()
    else:
        # 贪心 + 局部搜索
        best_s = np.ones(n, dtype=np.int8)
        best_s[h < 0] = -1
        for _ in range(n * 2):
            improved = False
            for i in range(n):
                s = best_s
                delta = 2 * s[i] * (h[i] + np.sum(J[i, :] * s) - J[i, i] * s[i])
                if delta > 1e-10:
                    s[i] = -s[i]
                    improved = True
            if not improved:
                break
    
    best_energy = energy(best_s)
    
    if verbose:
        print(f"  [BNBv2] 初始上界: {best_energy:.6f}")
    
    # ---- 变量排序: |h[i]| 降序 ----
    order = np.argsort(-np.abs(h))
    
    # ---- 预计算: 每行 J 的绝对值行和 (用于 Gershgorin 快速估计) ----
    J_abs_rowsum = np.sum(np.abs(J), axis=1)
    
    # ---- 下界计算 ----
    fixed = np.zeros(n, dtype=bool)
    partial_s = np.zeros(n, dtype=np.int8)
    
    # 增量式: 固定部分精确能量
    fixed_energy = 0.0  # sum_{i fixed} h_i*s_i + sum_{i<j, both fixed} J_ij*s_i*s_j
    
    def lower_bound(fixed_energy, fixed, partial_s):
        """
        标准Ising下界 = fixed_exact + sum_{unfixed i} -|a_i| + 0.5*m*min(0, lambda_min(J_sub))
        其中 a_i = h[i] + sum_{j fixed} J[i,j]*s_j
        """
        unfixed_mask = ~fixed
        unfixed_idx = np.where(unfixed_mask)[0]
        m = len(unfixed_idx)
        
        if m == 0:
            return fixed_energy
        
        # unfixed 线性项: a_i = h[i] + sum_{j fixed} J[i,j]*s_j
        s_fixed = partial_s.astype(np.float64)
        s_fixed[unfixed_mask] = 0  # 只用固定部分的值
        
        # J[i, fixed] @ s_fixed[fixed] 对每个 unfixed i
        if np.any(fixed):
            cross = J[np.ix_(unfixed_idx, np.where(fixed)[0])] @ s_fixed[fixed]
            a = h[unfixed_idx] + cross
        else:
            a = h[unfixed_idx]
        
        lb = fixed_energy - np.sum(np.abs(a))
        
        # unfixed-unfixed: 特征值下界
        if m >= 2:
            J_sub = J[np.ix_(unfixed_idx, unfixed_idx)]
            # 对称化 (应该已经对称, 但确保)
            J_sub = 0.5 * (J_sub + J_sub.T)
            try:
                eigvals = np.linalg.eigvalsh(J_sub)
                lambda_min = eigvals[0]
                if lambda_min < 0:
                    lb += 0.5 * m * lambda_min
            except np.linalg.LinAlgError:
                # fallback: sum-of-abs
                iu = np.triu_indices(m, k=1)
                lb += -np.sum(np.abs(J_sub[iu]))
        elif m == 1:
            pass  # J[i,i]=0, 无 unfixed-unfixed 贡献
        
        return lb
    
    # ---- DFS ----
    nodes = [0]
    pruned = [0]
    start_time = time.time()
    last_log = [start_time]
    
    def dfs(pos, fixed_energy):
        nonlocal best_energy, best_s
        
        if time.time() - start_time > time_limit:
            return
        
        nodes[0] += 1
        
        now = time.time()
        if now - last_log[0] > 30:
            last_log[0] = now
            elapsed = now - start_time
            print(f"  [BNBv2] {elapsed:.0f}s  nodes={nodes[0]}  pruned={pruned[0]}  best={best_energy:.6f}  depth={pos}/{n}")
        
        if pos == n:
            e = energy(partial_s)
            if e < best_energy - 1e-12:
                best_energy = e
                best_s = partial_s.copy()
                print(f"  [BNBv2] improved! energy={best_energy:.6f}  nodes={nodes[0]}  t={time.time()-start_time:.1f}s")
            return
        
        idx = order[pos]
        
        for val in [1, -1]:
            partial_s[idx] = val
            fixed[idx] = True
            
            # 增量计算固定部分能量 (向量化)
            # h[idx]*val + sum_{j fixed, j!=idx} J[idx,j]*val*partial_s[j]
            other_fixed = fixed.copy()
            other_fixed[idx] = False
            cross = 0.0
            if np.any(other_fixed):
                cross = val * np.dot(J[idx, other_fixed], partial_s[other_fixed].astype(np.float64))
            new_fixed_energy = fixed_energy + h[idx] * val + cross
            
            lb = lower_bound(new_fixed_energy, fixed, partial_s)
            
            if lb < best_energy - 1e-12:
                dfs(pos + 1, new_fixed_energy)
            else:
                pruned[0] += 1
            
            fixed[idx] = False
        
        partial_s[idx] = 0
    
    dfs(0, 0.0)
    elapsed = time.time() - start_time
    timed_out = elapsed >= time_limit
    
    if verbose:
        status = "超时" if timed_out else "完成"
        print(f"  [BNBv2] {status}: nodes={nodes[0]}, pruned={pruned[0]}, best={best_energy:.6f}, t={elapsed:.1f}s")
    
    return best_s, best_energy, nodes[0], elapsed, timed_out


if __name__ == '__main__':
    # 小测试
    np.random.seed(42)
    n = 20
    J = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            if np.random.random() < 0.3:
                J[i, j] = np.random.randn()
    J = J + J.T
    np.fill_diagonal(J, 0)
    h = np.random.randn(n) * 0.5
    
    s, e, nodes, t, to = solve_bnb_v2(J, h, time_limit=60, verbose=True)
    print(f"最优能量: {e:.6f}, 节点数: {nodes}, 时间: {t:.2f}s")
