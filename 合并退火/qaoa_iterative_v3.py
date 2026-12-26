"""
QAOA-in-QAOA 迭代消元法 v3 — 完整实现
========================================
北京玻色量子科技项目

核心思路：
  第1层：组合优化问题 → QUBO / Ising 模型（二次无约束二进制优化）
  第2层：不等式约束 → QUBO 罚项（多选一/至少选一/线性不等式→二次罚项编码）
  第3层：规模问题 → QAOA-in-QAOA 迭代消元（大问题→多轮分割→逐轮固定变量→压缩矩阵）
  第4层：自适应求解（根据子问题 qubit 数量自动选择暴力穷举/经典优化/QAOA）

v3 改进：
  - 全局投票对比：变量固定判断基于全体未固定变量的置信度分布，而非组内自比
  - 边权重传播：固定=1的变量将其边权重叠加到邻居对角线，形成"有效场"指导下一轮 QAOA
  - 链表图结构：QuboNode 双向链表 + neighbor 指针字典，O(1) 遍历/消元
  - 自适应阈值：根据全局置信度分布动态调整收敛阈值，防止对称死锁
  - 完整中文注释
"""

from __future__ import annotations

import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix, load_npz
from scipy.optimize import differential_evolution

# ═══════════════════════════════════════════════════════════════════════════
# 全局配置
# ═══════════════════════════════════════════════════════════════════════════

# 每组最大 qubit 数（QAOA 单次能处理的规模）
MAX_QUBITS = 10

# 每轮迭代中随机分割投-票的次数（不同分割 → 跨组验证）
VOTE_ROUNDS = 10

# 收敛阈值基础值（变量置信度需超过此值才考虑固定）
# 0.80 = 80%置信度; 0.92 = 92%置信度（保守，只固定最确定的变量）
CONSENSUS_THRESHOLD_BASE = 0.92

# 自适应阈值偏移（最终阈值 = max(基础阈值, 全局中位置信度 + 偏移)）
CONFIDENCE_OFFSET = 0.12

# 动态投票：最小共现次数（每对变量在同一子问题中出现的最少次数）
MIN_COAPPEAR = 3

# 指数权重增强：放大高权重变量的系数（1.0=默认开启，0=不增强）
BOOST_ALPHA = 1.0

# 动态投票上限（防止超大问题投票次数爆炸）
MAX_VOTE_ROUNDS = 200

# 不稳定参数范围：avg 在此范围内标记为"难区分/不稳定"
# avg ∈ [0.20, 0.80] 即投票均值不极端（对应置信度 < 0.60）
# 每次迭代中处于此范围的变量，unstable_count +1
UNSTABLE_RANGE = (0.20, 0.80)

# ═══════════════════════════════════════════════════════════════════════════
# 辅助函数：动态投票次数计算 + 指数权重增强
# ═══════════════════════════════════════════════════════════════════════════

def compute_dynamic_vote_rounds(
    n_vars: int,
    max_qubits: int,
    min_coappear: int = MIN_COAPPEAR,
    max_rounds: int = MAX_VOTE_ROUNDS
) -> int:
    """
    根据当前未固定变量数动态计算所需投票轮数。

    原理：
      两个变量要形成有效"共现投票"，它们必须在同一个子问题中。
      N 变量切分成大小为 K 的组时，任意两变量同组的概率 = (K-1)/(N-1)。
      要使每对变量至少共现 c 次，需要 V = ceil(c * (N-1) / (K-1))。

    参数:
      n_vars      : 当前未固定变量数 N
      max_qubits  : 每组最大 qubit 数 K
      min_coappear: 目标最小共现次数 c（≥1）
      max_rounds  : 上限防止爆炸

    返回:
      推荐的投票轮数（≥1）
    """
    if n_vars <= max_qubits:
        # 所有变量在一组内，1次就够，不走强制下线
        return max(1, min_coappear)

    # 核心公式: V = c * (N-1) / (K-1)
    v = int(np.ceil(min_coappear * (n_vars - 1) / (max_qubits - 1)))
    # 强制最低100次采样，保证统计充分（仅当 N > K 时生效）
    if n_vars > max_qubits:
        v = max(v, 100)
    return max(1, min(v, max_rounds))


def compute_importance_scores(linear: np.ndarray, quadratic: np.ndarray) -> np.ndarray:
    """
    计算每个变量的重要性分数。

    定义: imp_i = |h_i| + Σ_j |J_ij|
    直觉: 系数绝对值大的变量对目标函数贡献更大，应该更"确定"。

    参数:
      linear    : 线性系数 h_i（一维数组[n]）
      quadratic : 二次系数 J_ij（二维矩阵[n×n]，上三角）

    返回:
      importance: 一维数组[n]，归一化到 [0, 1]
    """
    n = len(linear)
    imp = np.abs(linear).copy()
    for i in range(n):
        for j in range(n):
            if i != j:
                imp[i] += abs(quadratic[i, j])
    # 归一化到 [0, 1]
    imp_max = imp.max()
    if imp_max > 1e-12:
        imp = imp / imp_max
    return imp


def boost_importance(
    linear: np.ndarray,
    quadratic: np.ndarray,
    alpha: float = BOOST_ALPHA
) -> Tuple[np.ndarray, np.ndarray]:
    """
    指数权重增强：将高权重变量的系数按指数放大。

    变换:
      h_i' = h_i * exp(alpha * imp_i)
      J_ij' = J_ij * exp(alpha * (imp_i + imp_j) / 2)  [对称放大]

    直觉:
      在 Ising 模型中，|h_i| 或 |J_ij| 大的变量贡献更多能量变化。
      放大它们的系数让求解器更容易"看见"正确答案。
      当 alpha=0 时不做任何变换。

    参数:
      linear    : 原始线性系数
      quadratic : 原始二次系数
      alpha     : 增强强度（越大越激进，0=不增强）

    返回:
      (boosted_linear, boosted_quadratic)
    """
    if alpha <= 1e-12:
        return linear.copy(), quadratic.copy()

    n = len(linear)
    imp = compute_importance_scores(linear, quadratic)

    # 线性项: h_i' = h_i * exp(alpha * imp_i)
    boost_factor = np.exp(alpha * imp)
    boosted_linear = linear * boost_factor

    # 二次项: J_ij' = J_ij * exp(alpha * (imp_i + imp_j) / 2)
    boosted_quadratic = quadratic.copy()
    for i in range(n):
        for j in range(i + 1, n):
            if abs(quadratic[i, j]) > 1e-12:
                avg_imp = (imp[i] + imp[j]) / 2.0
                factor = np.exp(alpha * avg_imp)
                boosted_quadratic[i, j] *= factor
                boosted_quadratic[j, i] *= factor

    return boosted_linear, boosted_quadratic


# ═══════════════════════════════════════════════════════════════════════════
# 第一部分：数据结构 —— 链表图（用结构体 + 指针表示求解空间）
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(eq=False)
class QuboNode:
    """
    QUBO 变量节点（结构体）。
    
    属性:
      var_id    : 变量编号（当前图内的局部 ID）
      diagonal  : 线性项系数 h_i（固定变量消元后会被邻居叠加）
      neighbors : 指向相邻节点的指针 → 边权重字典（等价于 J_ij）
      value     : 固定值（None=未固定, 0 或 1）
      _prev     : 链表前驱指针
      _next     : 链表后继指针
    
    消元语义:
      当一个邻居被固定为 1 时，其对偶耦合项 J_ij * x_i * x_j
      中的 x_j=1，退化为 J_ij * x_i，所以 J_ij 叠加到本节点 diagonal。
      这实现了"旧图边权重变成新表达式线性项"的物理含义。
    """
    var_id: int
    diagonal: float = 0.0
    neighbors: Dict["QuboNode", float] = field(default_factory=dict)
    value: Optional[int] = None
    _prev: Optional["QuboNode"] = field(default=None, repr=False)
    _next: Optional["QuboNode"] = field(default=None, repr=False)

    @property
    def is_fixed(self) -> bool:
        """是否已被固定（value 非 None）"""
        return self.value is not None

    def fix(self, val: int) -> None:
        """将节点固定为 0 或 1"""
        if val not in (0, 1):
            raise ValueError(f"只能固定为 0 或 1，收到: {val}")
        self.value = val


class QuboGraph:
    """
    QUBO 图：双向链表管理的节点集合。
    
    链表结构支持:
      - O(1) 从链表中摘除已固定节点（_remove_from_list）
      - O(n) 遍历所有未固定节点（iter_unfixed）
      - O(1) 通过 var_id 查找节点（nodes 字典）
    
    消元后的压缩:
      clone_unfixed() 深拷贝未固定部分生成新图，
      新图中每个节点的 diagonal 已包含被消元变量的贡献。
      旧图保留不动（用于调试），新图继续迭代。
    """

    def __init__(self):
        self.nodes: Dict[int, QuboNode] = {}   # var_id → 节点
        self._head: Optional[QuboNode] = None   # 链表头
        self._tail: Optional[QuboNode] = None   # 链表尾
        self.unfixed_count: int = 0             # 未固定节点计数

    # ── 链表操作 ──────────────────────────────────────────────────────────

    @staticmethod
    def _link(a: QuboNode, b: QuboNode) -> None:
        """将节点 a 和 b 在链表中首尾相连"""
        a._next = b
        b._prev = a

    def _remove_from_list(self, node: QuboNode) -> None:
        """O(1) 从双向链表中摘除节点（不删除节点对象本身）"""
        if node._prev:
            node._prev._next = node._next
        else:
            self._head = node._next
        if node._next:
            node._next._prev = node._prev
        else:
            self._tail = node._prev

    # ── 构建 ──────────────────────────────────────────────────────────────

    def add_node(self, var_id: int, diagonal: float = 0.0) -> QuboNode:
        """添加新节点到链表尾部"""
        node = QuboNode(var_id=var_id, diagonal=diagonal)
        self.nodes[var_id] = node
        if self._tail:
            self._link(self._tail, node)
        else:
            self._head = node
        self._tail = node
        self.unfixed_count += 1
        return node

    def add_edge(self, src_id: int, dst_id: int, weight: float) -> None:
        """添加无向边（双向添加到 neighbors 字典）"""
        src = self.nodes[src_id]
        dst = self.nodes[dst_id]
        src.neighbors[dst] = src.neighbors.get(dst, 0.0) + weight
        dst.neighbors[src] = dst.neighbors.get(src, 0.0) + weight

    @classmethod
    def from_matrix(cls, linear: np.ndarray, quadratic: np.ndarray) -> "QuboGraph":
        """从 QUBO 矩阵构建图（linear=对角线, quadratic=上三角耦合项）"""
        graph = cls()
        n = len(linear)
        # 步骤1: 创建所有节点（带线性项）
        for i in range(n):
            graph.add_node(i, diagonal=float(linear[i]))
        # 步骤2: 添加边（只遍历上三角，避免重复）
        for i in range(n):
            for j in range(i + 1, n):
                w = quadratic[i, j]
                if abs(w) > 1e-12:
                    graph.add_edge(i, j, float(w))
        return graph

    @classmethod
    def from_sparse(cls, linear_vec: np.ndarray, quad_sparse) -> "QuboGraph":
        """
        从稀疏矩阵构建图（适用于大规模 Ising 数据）。
        
        参数:
          linear_vec: 1D 线性项数组，长度 = n_vars
          quad_sparse: 稀疏矩阵 (n_vars × n_vars)，上三角存储耦合项
        """
        from scipy.sparse import issparse
        if not issparse(quad_sparse):
            raise TypeError("quad_sparse 必须是稀疏矩阵 (csr/csc/coo)")

        graph = cls()
        n = len(linear_vec)
        # 创建所有节点
        for i in range(n):
            if linear_vec[i] != 0 or True:
                graph.add_node(i, diagonal=float(linear_vec[i]))

        # 添加边（只处理上三角，避免重复）
        coo = quad_sparse.tocoo()
        for i, j, v in zip(coo.row, coo.col, coo.data):
            if i < j and abs(v) > 1e-12:
                graph.add_edge(i, j, float(v))
        return graph

    # ── 遍历 ──────────────────────────────────────────────────────────────

    def iter_unfixed(self):
        """生成器：按链表顺序遍历所有未固定节点"""
        cur = self._head
        while cur:
            if not cur.is_fixed:
                yield cur
            cur = cur._next

    def get_unfixed_ids(self) -> List[int]:
        """获取所有未固定节点的 var_id 列表"""
        return [n.var_id for n in self.iter_unfixed()]

    # ── 消元核心 ──────────────────────────────────────────────────────────
    # 这是"旧图边权重变成新表达式"的关键实现

    def eliminate_fixed(self, node: QuboNode) -> float:
        """
        消元一个已固定节点，将其贡献合并到剩余图中。
        
        算法:
          固定=1:
            - diagonal 贡献常数项
            - 每条对偶边 J_ij * x_i * x_j 中 x_i=1，退化为 J_ij * x_j
              → 将 J_ij 叠加到邻居 j 的 diagonal（这就是"旧图边权重→新表达式"）
            - 如果邻居也被固定了，则贡献为 J_ij * x_j（常数项）
          固定=0:
            - 节点丢弃，无额外常数贡献
        
        返回: 本次消元新增的常数项
        """
        if not node.is_fixed:
            raise ValueError(f"节点 {node.var_id} 尚未固定，无法消元")

        constant_delta = 0.0

        if node.value == 1:
            # 对角线贡献常数项: h_i * x_i → h_i * 1 = h_i
            constant_delta += node.diagonal

            # 遍历所有邻居，将边权重传播到剩余图中
            for neighbor, weight in node.neighbors.items():
                if not neighbor.is_fixed:
                    # neighbor 未固定: J_ij * x_i * x_j → J_ij * 1 * x_j
                    # → 将 J_ij 叠加到 neighbor.diagonal（新表达式的线性项系数）
                    neighbor.diagonal += weight
                else:
                    # neighbor 已固定: J_ij * x_i * x_j → J_ij * 1 * neighbor.value
                    # → 常数项
                    constant_delta += weight * neighbor.value

                # 从邻居的 neighbors 字典中删除本节点（图已消元，不再需要这条边）
                neighbor.neighbors.pop(node, None)

        # 固定=0: 直接丢弃，没有额外常数贡献
        # (node.value == 0 → h_i * 0 = 0, J_ij * 0 * x_j = 0)

        # 从链表中摘除
        self._remove_from_list(node)
        # 从 ID 索引中移除
        self.nodes.pop(node.var_id, None)
        self.unfixed_count -= 1

        return constant_delta

    # ── 压缩拷贝 ──────────────────────────────────────────────────────────

    def clone_unfixed(self) -> Tuple["QuboGraph", Dict[int, int]]:
        """
        深拷贝所有未固定节点，生成压缩后的新图。
        
        关键: 
          新图中每个节点的 diagonal 已包含被消元变量的贡献。
          例如: 旧图中变量 A 固定为 1 → A 的边权重叠加到 B 的 diagonal
          → 新图中 B 的 diagonal = 原始 B.diagonal + 来自 A 的 J_AB
          → 这就是"固定参数结合旧图边权重变成新表达式"
        
        返回:
          (新图, old_var_id → new_var_id 映射)
        """
        new_graph = QuboGraph()
        old_to_new: Dict[int, int] = {}   # 旧图 var_id → 新图 var_id
        new_id = 0

        # 步骤1: 复制节点（新 ID 从 0 开始连续编号）
        old_unfixed = list(self.iter_unfixed())
        for old_node in old_unfixed:
            # 对角线值已包含前几轮消元的贡献
            new_graph.add_node(new_id, diagonal=old_node.diagonal)
            old_to_new[old_node.var_id] = new_id
            new_id += 1

        # 步骤2: 复制边（只复制两端都未固定的边）
        for old_node in old_unfixed:
            new_src = old_to_new[old_node.var_id]
            for old_nb, w in old_node.neighbors.items():
                if not old_nb.is_fixed:
                    new_dst = old_to_new[old_nb.var_id]
                    # 只添加一次（src < dst），避免重复
                    if new_src < new_dst:
                        new_graph.add_edge(new_src, new_dst, w)

        return new_graph, old_to_new

    # ── 提取子图 ──────────────────────────────────────────────────────────

    def extract_sub_qubo(self, node_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取指定节点集合的子 QUBO 矩阵。
        
        这是"从大图中切出一小片塞进 QAOA"的核心操作。
        返回的线性项包含:
          - 节点自身的 diagonal（含之前消元叠加的贡献）
          - 与子图内其他节点的耦合项（从 neighbors 提取，上三角存储）
        
        返回:
          (linear: 1D 数组[n], quadratic: 2D 矩阵[n×n] 上三角)
        """
        k = len(node_ids)
        id_to_idx = {vid: idx for idx, vid in enumerate(node_ids)}
        linear = np.zeros(k)
        quadratic = np.zeros((k, k))

        for vid in node_ids:
            node = self.nodes[vid]
            idx = id_to_idx[vid]
            # 线性项：节点的 diagonal（包含消元叠加的"有效场"）
            linear[idx] = node.diagonal
            # 二次项：只包含子图内的边
            for nb, w in node.neighbors.items():
                if nb.var_id in id_to_idx:
                    j = id_to_idx[nb.var_id]
                    if idx < j:
                        quadratic[idx, j] = w
                    elif j < idx:
                        quadratic[j, idx] = w

        return linear, quadratic

    def __repr__(self) -> str:
        fixed = self.unfixed_count if self.nodes else 0
        total = len(self.nodes)
        return f"QuboGraph(nodes={total}, unfixed={self.unfixed_count})"


# ═══════════════════════════════════════════════════════════════════════════
# 第二部分：求解器 —— 根据 qubit 数量自适应选择策略
# ═══════════════════════════════════════════════════════════════════════════

def suggest_solver(n_qubits: int) -> Dict:
    """
    根据子问题的 qubit 数量建议求解策略。
    
    策略分级:
      n ≤ 15  : 暴力穷举（精确，2^n 枚举所有可能）
      n ≤ 25  : 经典差分进化优化器（scipy，适合中等规模）
      n > 25  : 浅 QAOA 或经典近似（后续接入 MindQuantum）
    
    返回: {"method": str, "params": dict}
    """
    if n_qubits <= 0:
        return {"method": "trivial", "params": {}}
    if n_qubits <= 15:
        # 2^15 = 32768，完全可行
        return {"method": "bruteforce", "params": {}}
    if n_qubits <= 25:
        # 经典优化器，差分进化
        return {"method": "classical", "params": {"maxiter": 250, "popsize": 25}}
    if n_qubits <= 35:
        # 较大规模，减少迭代数
        return {"method": "classical", "params": {"maxiter": 150, "popsize": 20}}
    # 超大规模：轻量优化
    return {"method": "classical", "params": {"maxiter": 80, "popsize": 12}}


def solve_bruteforce(linear: np.ndarray, quadratic: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    暴力穷举求解 QUBO（n ≤ 15 时精确）。
    
    枚举所有 2^n 种赋值，返回能量最小的比特串和对应能量。
    """
    n = len(linear)
    if n == 0:
        return np.array([], dtype=int), 0.0
    if n == 1:
        e0, e1 = 0.0, float(linear[0])
        return (np.array([0]), e0) if e0 <= e1 else (np.array([1]), e1)

    best_energy = float('inf')
    best_bits = None
    for bits_int in range(1 << n):
        bits = np.array([(bits_int >> (n - 1 - i)) & 1 for i in range(n)], dtype=int)
        energy = float(bits @ np.triu(quadratic, 1) @ bits + linear @ bits)
        if energy < best_energy:
            best_energy = energy
            best_bits = bits
    return best_bits, best_energy


def solve_classical(
    linear: np.ndarray,
    quadratic: np.ndarray,
    maxiter: int = 200,
    popsize: int = 20
) -> Tuple[np.ndarray, float]:
    """
    经典差分进化优化器求解 QUBO。
    
    原理:
      用连续松弛 [0,1]^n 空间搜索，最后 round() 得到离散解。
      差分进化是全局优化器，对非凸 QUBO 景观有较好的鲁棒性。
    """
    n = len(linear)
    if n == 0:
        return np.array([], dtype=int), 0.0
    if n == 1:
        e0, e1 = 0.0, float(linear[0])
        return (np.array([0]), e0) if e0 <= e1 else (np.array([1]), e1)

    def energy(bits_cont):
        """连续松弛的能量函数：bits_cont ∈ [0,1]^n, round 后计算 QUBO 能量"""
        bits = np.round(bits_cont).astype(int)
        return float(bits @ np.triu(quadratic, 1) @ bits + linear @ bits)

    bounds = [(0.0, 1.0)] * n
    result = differential_evolution(
        energy,
        bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=42,
        atol=1e-8,
        polish=False,   # 二值化后无需 polish
        disp=False
    )
    best_cont = result.x
    best_bits = np.round(best_cont).astype(int)
    best_energy = float(best_bits @ np.triu(quadratic, 1) @ best_bits + linear @ best_bits)
    return best_bits, best_energy


def solve_qubo(
    linear: np.ndarray,
    quadratic: np.ndarray,
    verbose: bool = False
) -> Tuple[np.ndarray, float]:
    """
    混合求解器：根据 qubit 数量自动选择求解策略。
    
    这是"不同 qubit 数量自适应"的核心入口。
    对小规模子问题用暴力穷举（精确），对中大规模用经典优化器。
    后续可无缝替换为 MindQuantum QAOA 求解器。
    """
    n = len(linear)
    suggestion = suggest_solver(n)
    method = suggestion["method"]
    params = suggestion["params"]

    if method == "trivial":
        return np.array([], dtype=int), 0.0
    if method == "bruteforce":
        return solve_bruteforce(linear, quadratic)
    if method == "classical":
        if verbose:
            print(f"  [求解] n={n}, 方法=差分进化, maxiter={params.get('maxiter', 200)}")
        return solve_classical(linear, quadratic, **params)
    raise ValueError(f"未知求解方法: {method}")


# ═══════════════════════════════════════════════════════════════════════════
# 第三部分：迭代消元主算法（全局投票 + 边权重传播）
# ═══════════════════════════════════════════════════════════════════════════

def iterative_elimination(
    graph: QuboGraph,
    max_qubits: int = MAX_QUBITS,
    vote_rounds: Optional[int] = None,
    consensus_threshold: float = CONSENSUS_THRESHOLD_BASE,
    confidence_offset: float = CONFIDENCE_OFFSET,
    boost_alpha: float = 1.0,
    min_coappear: int = MIN_COAPPEAR,
    verbose: bool = True
) -> Tuple[Dict[int, int], float]:
    """
    QAOA-in-QAOA 迭代消元主算法 (v4 动态投票 + 指数增强版)。

    算法流程（每轮迭代）:
      1. 将所有未固定变量随机洗牌 → 分割成 max_qubits 大小的小组
      2. 重复 vote_rounds 次（每次分割不同）→ 每个变量积累跨组投票
         - 如果 vote_rounds=None，每轮动态计算：V = c*(N-1)/(K-1)
      3. 全局投票对比:
         - 计算每个变量的置信度 = max(均值, 1-均值)
         - 计算全体未固定变量的中位置信度（背景噪声）
         - 自适应阈值 = max(基础阈值, 中位置信度 + 偏移量)
         - 只有置信度超过自适应阈值的变量才被固定
      4. 固定变量 → eliminate_fixed() 消元:
         - 固定=0: 丢弃
         - 固定=1: diagonal + 边权重叠加到邻居 diagonal → "旧图边→新表达式"
      5. clone_unfixed() 生成压缩后新图 → 新图中对角线已包含消元贡献
      6. 重复直至全部固定或死锁

    v4 新增:
      - 动态投票: vote_rounds=None 时按 N 自动计算，保证每对变量共现≥c次
      - 指数增强: boost_alpha=1.0 默认开启，放大高权重变量的系数

    参数:
      graph              : 初始 QuboGraph
      max_qubits         : 每组最大 qubit 数
      vote_rounds        : 每轮投票次数（None=动态计算）
      consensus_threshold: 收敛阈值基础值
      confidence_offset  : 自适应阈值偏移量
      boost_alpha        : 指数增强强度（1.0=默认开启，0=不增强，推荐0.5~1.5）
      min_coappear       : 动态投票目标最小共现次数（仅 vote_rounds=None 时使用）
      verbose            : 是否打印详细状态

    返回:
      ({原始var_id: 固定值}, 累积常数项)
    """
    current_graph = graph
    constant_term = 0.0          # 累积常数项（消元过程逐步累加）
    all_fixed: Dict[int, int] = {}  # 原始 var_id → 固定值
    round_num = 0
    # ID 映射: 当前图 var_id → 原始 var_id（初始恒等映射）
    id_mapping: Dict[int, int] = {vid: vid for vid in graph.nodes}

    # ── 不稳定参数追踪（v5 新增）────────────────────────────
    # unstable_count[orig_id] = 该参数被标记为"不稳定"的迭代轮次数
    unstable_count: Dict[int, int] = {}
    # avg_history[orig_id] = [(round_num, avg), ...] 记录每次迭代的 avg
    avg_history: Dict[int, List[Tuple[int, float]]] = {}
    # round_stats = [(round_num, n_unstable, n_total, avg_of_unstable), ...]
    round_stats: List[Tuple[int, int, int, float]] = []

    while current_graph.unfixed_count > 0:
        round_num += 1
        unfixed_ids = current_graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)

        if verbose:
            print(f"\n{'='*60}")
            print(f"第 {round_num} 轮 | 剩余变量: {n_unfixed} | 累积常数: {constant_term:.4f}")
            print(f"{'='*60}")

        # ── 步骤1: 动态计算投票轮数（v4 新增）────────────────────
        # 每轮消元前根据当前剩余变量数重新计算需要的投票次数。
        # 公式: V = ceil(c * (N-1) / (K-1))
        # 直觉: N 越小（消元后期），需要的投票也越少。
        if vote_rounds is None:
            effective_vote_rounds = compute_dynamic_vote_rounds(
                n_unfixed, max_qubits, min_coappear=min_coappear
            )
        else:
            effective_vote_rounds = vote_rounds

        # ── 步骤2: 多轮随机分割 → 跨组投票 ────────────────────────
        # 每次洗牌不同，同一变量会被分到不同组。
        # 组内"邻居"不同 → 给的票也不同。
        # 如果某个变量在所有不同分组下都投同样的值，说明它对邻居不敏感，
        # 很可能在全局解中也是这个值 → 应该固定。
        vote_map: Dict[int, List[int]] = {vid: [] for vid in unfixed_ids}

        t_vote_start = time.time()
        for shuffle_idx in range(effective_vote_rounds):
            shuffled = unfixed_ids.copy()
            random.shuffle(shuffled)
            groups = [shuffled[i:i + max_qubits] for i in range(0, n_unfixed, max_qubits)]

            for group in groups:
                linear_sub, quad_sub = current_graph.extract_sub_qubo(group)

                # 指数权重增强（v4 新增）
                if boost_alpha > 1e-12:
                    linear_sub, quad_sub = boost_importance(
                        linear_sub, quad_sub, alpha=boost_alpha
                    )

                bits, _ = solve_qubo(linear_sub, quad_sub)

                for idx, vid in enumerate(group):
                    vote_map[vid].append(int(bits[idx]))

        t_vote = time.time() - t_vote_start

        if verbose:
            # 显示投票轮次和组结构
            first_groups = [unfixed_ids[i:i+max_qubits] for i in range(0, n_unfixed, max_qubits)]
            group_sizes = [len(g) for g in first_groups]
            mode_str = "自动" if vote_rounds is None else f"固定{vote_rounds}"
            print(f"  投票: {effective_vote_rounds} 次 ({mode_str}) x {len(group_sizes)} 组 "
                  f"(组大小={group_sizes}) | 耗时 {t_vote:.2f}s")
            if boost_alpha > 1e-12:
                print(f"       指数增强: alpha={boost_alpha}")

        # ── 步骤3: 全局投票对比（v3 核心改进） ──────────────────────
        # 不是组内自比，而是将所有变量的置信度放在一起看分布。
        # 只有"明显比其他人更确定"的变量才被固定。
        # 这解决了对称死锁问题：当所有变量都 50/50 时，没人被固定；
        # 当某几个变量信号明显强于噪声时，它们先被固定。

        vote_stats = {}   # vid → {"avg": 均值, "conf": 置信度, "val": 预测值}
        for vid, votes in vote_map.items():
            avg = np.mean(votes)
            conf = max(avg, 1.0 - avg)  # 置信度 ∈ [0.5, 1.0]
            val = 1 if avg >= 0.5 else 0
            vote_stats[vid] = {"avg": avg, "conf": conf, "val": val}

            # ── 不稳定参数追踪（v5 新增）────────────────────────────
            orig_id = id_mapping.get(vid, vid)
            # 记录本次迭代的 avg
            if orig_id not in avg_history:
                avg_history[orig_id] = []
            avg_history[orig_id].append((round_num, avg))

            # avg 在 [UNSTABLE_RANGE[0], UNSTABLE_RANGE[1]] 内 → 标记为不稳定
            if UNSTABLE_RANGE[0] <= avg <= UNSTABLE_RANGE[1]:
                unstable_count[orig_id] = unstable_count.get(orig_id, 0) + 1

        # 全局置信度分布（用于计算背景噪声水平）
        confidences = np.array([s["conf"] for s in vote_stats.values()])
        median_conf = float(np.median(confidences))
        mean_conf = float(np.mean(confidences))

        # 自适应阈值:
        #   正常情况（全局置信度高）: 用基础阈值，全部通过的直接固定
        #   对称情况（全局置信度低）: 提高阈值 = 中位 + offset，
        #     只有显著高于背景噪声的变量才被固定
        #   核心直觉:
        #     - 当所有人都很确定 → 直接信任结果
        #     - 当所有人都不确定（50/50 对称）→ 只固定明显突出的
        if median_conf >= consensus_threshold:
            # 全局置信度高，直接用基础阈值
            effective_threshold = consensus_threshold
        else:
            # 全局置信度低（对称瓶颈），提高门槛
            effective_threshold = min(1.0, max(consensus_threshold, median_conf + confidence_offset))

        # 筛选出达到自适应阈值的变量
        newly_fixed = []
        still_unfixed = []
        n_unstable_this_round = 0
        for vid, stats in vote_stats.items():
            orig_id = id_mapping.get(vid, vid)
            # 本轮不稳定统计
            if UNSTABLE_RANGE[0] <= stats["avg"] <= UNSTABLE_RANGE[1]:
                n_unstable_this_round += 1
            if stats["conf"] >= effective_threshold:
                newly_fixed.append((vid, stats["val"]))
            else:
                still_unfixed.append(vid)
        # 记录本轮不稳定比例统计
        n_total = len(vote_stats)
        avg_of_unstable = 0.0
        if n_unstable_this_round > 0:
            unstable_avgs = [vote_stats[vid]["avg"] for vid in vote_stats
                            if UNSTABLE_RANGE[0] <= vote_stats[vid]["avg"] <= UNSTABLE_RANGE[1]]
            avg_of_unstable = float(np.mean(unstable_avgs))
        round_stats.append((round_num, n_unstable_this_round, n_total, avg_of_unstable))

        if verbose:
            print(f"  全局置信度分布: 均值={mean_conf:.4f}, 中位={median_conf:.4f}")
            print(f"  自适应阈值: {effective_threshold:.4f} "
                  f"(基础={consensus_threshold}, 中位={median_conf:.4f}+{confidence_offset})")
            print(f"  → 本轮固定: {len(newly_fixed)}, 仍悬置: {len(still_unfixed)}")

            # 展示投票细节（前几个固定变量的置信度）
            if newly_fixed:
                sorted_fixed = sorted(newly_fixed, key=lambda x: -vote_stats[x[0]]["conf"])
                for vid, val in sorted_fixed[:5]:
                    s = vote_stats[vid]
                    print(f"    变量 {vid:4d} → {val} | 置信度={s['conf']:.4f} "
                          f"(均值={s['avg']:.4f}, {len(vote_map[vid])}票)")
                if len(newly_fixed) > 5:
                    print(f"    ... 还有 {len(newly_fixed)-5} 个")

        # ── 步骤4: 死锁检测 ────────────────────────────────────────
        if not newly_fixed:
            print(f"\n  [!] 第 {round_num} 轮无新变量收敛 -- 对称死锁！")
            print(f"       全局置信度太低 (中位={median_conf:.4f})，所有变量都 50/50")
            print(f"       强制按多数票分配剩余 {len(still_unfixed)} 个变量")

            for vid in still_unfixed:
                avg = np.mean(vote_map[vid])
                val = 1 if avg >= 0.5 else 0
                newly_fixed.append((vid, val))

        # ── 步骤5: 固定 + 消元（边权重传播） ────────────────────────
        for vid, val in newly_fixed:
            node = current_graph.nodes[vid]
            node.fix(val)
            # 核心: eliminate_fixed 将节点贡献传播到剩余变量
            #  固定=1 → diagonal 贡献常数 + 边权重叠加到邻居 diagonal
            #  固定=0 → 直接丢弃
            const_contrib = current_graph.eliminate_fixed(node)
            constant_term += const_contrib

            # 记录到最终结果（使用原始 var_id）
            original_id = id_mapping.get(vid, vid)
            all_fixed[original_id] = val

        # ── 步骤6: 压缩拷贝 ────────────────────────────────────────
        # 新图中每个节点的 diagonal 已包含前几轮消元的全部贡献。
        # 这就是"固定参数结合旧图边权重变成新表达式"的体现。
        if current_graph.unfixed_count > 0:
            new_graph, old_to_new = current_graph.clone_unfixed()

            # 更新 ID 映射（追踪每个变量对应原始哪个 ID）
            new_id_mapping: Dict[int, int] = {}
            for old_vid, new_vid in old_to_new.items():
                new_id_mapping[new_vid] = id_mapping.get(old_vid, old_vid)
            id_mapping = new_id_mapping

            current_graph = new_graph
            if verbose:
                print(f"  → 压缩为新图: {current_graph}")

    # ── 汇总输出 ────────────────────────────────────────────────────
    if verbose:
        print(f"\n{'='*60}")
        print(f"迭代消元完成！")
        print(f"  总轮数: {round_num}")
        print(f"  固定变量总数: {len(all_fixed)}")
        print(f"  累积常数项: {constant_term:.6f}")
        n_one = sum(1 for v in all_fixed.values() if v == 1)
        n_zero = len(all_fixed) - n_one
        print(f"  取值 1: {n_one}, 取值 0: {n_zero}")
        print(f"{'='*60}")

    # ── 不稳定参数分析报告（v5 新增）────────────────────
    if verbose and round_stats:
        print(f"\n{'='*60}")
        print(f"  不稳定参数追踪分析（avg ∈ [{UNSTABLE_RANGE[0]:.2f}, {UNSTABLE_RANGE[1]:.2f}]）")
        print(f"{'='*60}")

        # 报告1: 每轮不稳定比例变化
        print(f"\n  [报告1] 每轮不稳定参数比例（随迭代深入变化）:")
        print(f"  {'轮次':<6} {'剩余变量':<10} {'不稳定数':<10} {'不稳定比例':<12} {'不稳定avg':<10}")
        print(f"  {'-'*54}")
        for rn, nu, nt, uavg in round_stats:
            ratio = nu / nt if nt > 0 else 0
            uavg_str = f"{uavg:.4f}" if nu > 0 else "   --   "
            print(f"  {rn:<6} {nt:<10} {nu:<10} {ratio*100:<11.1f}% {uavg_str}")

        # 报告2: 最不稳定的参数（被标记次数最多的）
        print(f"\n  [报告2] 最不稳定参数 TOP 10（被标记次数最多）:")
        sorted_unstable = sorted(unstable_count.items(), key=lambda x: -x[1])
        print(f"  {'原始ID':<10} {'标记次数':<10} {'最后avg':<12} {'avg趋势'}")
        print(f"  {'-'*54}")
        for orig_id, cnt in sorted_unstable[:10]:
            history = avg_history.get(orig_id, [])
            if history:
                first_avg = history[0][1]
                last_avg = history[-1][1]
                if len(history) >= 2:
                    # 计算趋势：最后3个avg的平均值 vs 最初3个avg的平均值
                    n_recent = min(3, len(history))
                    n_early = min(3, len(history))
                    recent_avg = np.mean([h[1] for h in history[-n_recent:]])
                    early_avg = np.mean([h[1] for h in history[:n_early]])
                    trend = "→ 趋稳" if abs(recent_avg - 0.5) > abs(early_avg - 0.5) else "→ 更摇摆"
                else:
                    trend = "  仅1轮"
                last_avg_str = f"{last_avg:.4f}"
            else:
                last_avg_str = "  --  "
                trend = "  未知 "
            print(f"  {orig_id:<10} {cnt:<10} {last_avg_str:<12} {trend}")

        # 报告3: avg 下降分析（随迭代深入，avg 是否更趋近 0.5？）
        print(f"\n  [报告3] avg 分布变化（迭代深入是否更难区分？）:")
        if len(round_stats) >= 2:
            early_unstable_ratio = round_stats[0][1] / round_stats[0][2] if round_stats[0][2] > 0 else 0
            late_unstable_ratio = round_stats[-1][1] / round_stats[-1][2] if round_stats[-1][2] > 0 else 0
            print(f"  初期不稳定比例: {early_unstable_ratio*100:.1f}%")
            print(f"  末期不稳定比例: {late_unstable_ratio*100:.1f}%")
            if late_unstable_ratio > early_unstable_ratio:
                print(f"  → 随迭代深入，不稳定参数比例 ↑（更难区分）")
            else:
                print(f"  → 随迭代深入，不稳定参数比例 ↓（逐步收敛）")

        print(f"{'='*60}")

    return all_fixed, constant_term


# ═══════════════════════════════════════════════════════════════════════════
# 第四部分：项目数据加载（从 Ising 模型的 npz 文件）
# ═══════════════════════════════════════════════════════════════════════════

def load_ising_data(
    data_dir: str = r"D:\玻色\合并退火\data",
    constraint_name: str = "A_constraint_old.npz",
    obj_name: str = "A_obj1.npz"
) -> Tuple[np.ndarray, csr_matrix]:
    """
    从项目 npz 文件加载 Ising 模型数据。
    
    A_obj1.npz:  目标函数矩阵（对角为主，12865×12865, 12865 非零 = 纯线性项）
    A_constraint_old.npz: 约束矩阵（对称，12865×12865, 3.7M 非零）
    
    组合方式:
      QUBO = 目标矩阵 + 罚系数 * 约束矩阵
      罚系数控制约束的"硬度"：越大越强制满足约束
    
    返回:
      (线性项数组 [n_vars], 二次项稀疏矩阵 [n_vars×n_vars])
    """
    import os

    constraint_path = os.path.join(data_dir, constraint_name)
    obj_path = os.path.join(data_dir, obj_name)

    if not os.path.exists(constraint_path):
        raise FileNotFoundError(f"约束矩阵不存在: {constraint_path}")
    if not os.path.exists(obj_path):
        raise FileNotFoundError(f"目标矩阵不存在: {obj_path}")

    # 加载目标函数（对角线）
    obj = load_npz(obj_path)
    linear = obj.diagonal()  # 1D 数组，长度 12865

    # 加载约束矩阵
    constraint = load_npz(constraint_path)

    print(f"[加载] 目标矩阵: {obj.shape}, 对角线非零: {(linear != 0).sum()}")
    print(f"[加载] 约束矩阵: {constraint.shape}, 非零: {constraint.nnz}")

    return linear, constraint


def extract_subproblem(
    linear: np.ndarray,
    constraint_sparse,
    n_vars: int = 80,
    start_idx: int = 0,
    penalty: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从完整 Ising 数据中提取指定规模的子问题。
    
    参数:
      linear           : 完整线性项数组
      constraint_sparse: 完整稀疏约束矩阵
      n_vars           : 提取的变量数（子问题规模）
      start_idx        : 起始变量索引
      penalty          : 约束罚系数（越大 → 约束越硬）
    
    返回:
      (linear_sub [n_vars], quad_sub [n_vars×n_vars] 稠密矩阵)
    
    注意:
      约束矩阵是对称的，提取子矩阵后需对称化。
      最终 QUBO = linear_sub + penalty * quad_constraint_sub
    """
    # 提取子矩阵
    end_idx = start_idx + n_vars
    sub_linear = linear[start_idx:end_idx].copy()
    sub_constraint = constraint_sparse[start_idx:end_idx, start_idx:end_idx]

    # 转为稠密（n_vars 规模可控）
    quad_constraint = sub_constraint.toarray()
    # 对称化: (C + C^T) / 2
    quad_constraint = (quad_constraint + quad_constraint.T) * 0.5

    # 组合：QUBO = 目标（线性） + penalty * 约束（二次）
    # 约束对角项 C_ii·x_i² = C_ii·x_i（x∈{0,1}），归入线性项而非丢弃
    linear_sub = sub_linear + penalty * np.diag(quad_constraint)
    quad_sub = penalty * quad_constraint

    # 对角线从二次矩阵中移除（已并入线性项）
    np.fill_diagonal(quad_sub, 0.0)

    # 统计
    triu_nnz = int(np.sum(np.triu(quad_sub, 1) != 0))
    diag_nnz = int(np.sum(linear_sub != 0))
    total_params = triu_nnz + diag_nnz

    print(f"[提取] {n_vars} 变量子问题 (row {start_idx}:{end_idx})")
    print(f"  二次项（边）: {triu_nnz}, 线性项: {diag_nnz}")
    print(f"  总参数: {total_params}, 罚系数: {penalty}")

    return linear_sub, quad_sub


# ═══════════════════════════════════════════════════════════════════════════
# 第五部分：测试与演示
# ═══════════════════════════════════════════════════════════════════════════

def compute_qubo_energy(linear: np.ndarray, quad: np.ndarray, bits: np.ndarray) -> float:
    """计算 QUBO 能量: E(x) = x^T Q x + h^T x"""
    return float(bits @ quad @ bits + linear @ bits)


def test_random_qubo(n_vars: int = 30, verbose: bool = True):
    """
    测试1: 随机 QUBO 验证（小规模，可与暴力穷举对比）。
    
    生成一个有结构的随机 QUBO（非纯随机，有部分零值），
    用迭代消元求解并与暴力穷举对比。
    """
    np.random.seed(42)
    random.seed(42)

    if verbose:
        print("=" * 60)
        print(f"测试1: 随机 QUBO — {n_vars} 变量")
        print("=" * 60)

    # 生成稀疏随机 QUBO（密度 ~30%）
    linear = np.random.randn(n_vars) * 0.5
    quad = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if random.random() < 0.3:  # 30% 概率生成边
                w = np.random.randn() * 0.5
                quad[i, j] = w
                quad[j, i] = w

    # 暴力穷举作为 ground truth
    t0 = time.time()
    exact_bits, exact_energy = solve_bruteforce(linear, quad)
    t_exact = time.time() - t0

    # 构建图
    graph = QuboGraph.from_matrix(linear, quad)

    # 迭代消元
    t0 = time.time()
    result, const_term = iterative_elimination(
        graph,
        max_qubits=7,
        vote_rounds=8,
        consensus_threshold=0.80,
        confidence_offset=0.12,
        verbose=verbose
    )
    t_iter = time.time() - t0

    result_vec = np.array([result.get(i, 0) for i in range(n_vars)])
    iter_energy = compute_qubo_energy(linear, quad, result_vec)
    match = np.sum(result_vec == exact_bits)

    if verbose:
        print(f"\n[结果对比]")
        print(f"  迭代消元: {result_vec}")
        print(f"  暴力穷举: {exact_bits}")
        print(f"  匹配: {match}/{n_vars} = {match/n_vars*100:.1f}%")
        print(f"  能量: 迭代={iter_energy:.6f}, 精确={exact_energy:.6f}, "
              f"差距={iter_energy - exact_energy:.6f}")
        print(f"  耗时: 迭代={t_iter:.2f}s, 暴力={t_exact:.2f}s")

    return {
        "n_vars": n_vars,
        "match_rate": match / n_vars,
        "energy_gap": iter_energy - exact_energy,
        "iter_time": t_iter,
        "exact_time": t_exact,
        "rounds": "N/A",
        "energy": iter_energy,
        "const_term": const_term,
    }


def test_ising_subproblem(
    data_dir: str = r"D:\玻色\合并退火\data",
    n_vars: int = 60,
    start_idx: int = 0,
    penalty: float = 1.0,
    max_qubits: int = 8,
    verbose: bool = True
):
    """
    测试2: 项目真实 Ising 模型数据子问题。
    
    从 A_obj1.npz + A_constraint_old.npz 加载数据，
    提取 n_vars 规模的子问题，用迭代消元求解。
    
    参数规模验证:
      - 60 变量: ~1700 边 + 60 对角 ≈ 1760 参数 ✓ "数千参数、数十比特"
      - 80 变量: ~3100 边 + 80 对角 ≈ 3180 参数 ✓
    """
    if verbose:
        print("\n" + "=" * 60)
        print(f"测试2: 真实 Ising 数据 — {n_vars} 变量 ({start_idx}:{start_idx+n_vars})")
        print("=" * 60)

    # 加载数据
    linear_full, constraint_full = load_ising_data(data_dir)

    # 提取子问题
    linear_sub, quad_sub = extract_subproblem(
        linear_full, constraint_full,
        n_vars=n_vars, start_idx=start_idx, penalty=penalty
    )

    # 构建图（使用稀疏方式）
    graph = QuboGraph.from_matrix(linear_sub, quad_sub)

    if verbose:
        print(f"[构建] 图: {len(graph.nodes)} 节点, "
              f"边数: {sum(len(n.neighbors) for n in graph.nodes.values()) // 2}")
        print()

    # 迭代消元
    t0 = time.time()
    result, const_term = iterative_elimination(
        graph,
        max_qubits=max_qubits,
        vote_rounds=10,
        consensus_threshold=0.80,
        confidence_offset=0.12,
        verbose=verbose
    )
    t_iter = time.time() - t0

    result_vec = np.array([result.get(i, 0) for i in range(n_vars)])
    energy = compute_qubo_energy(linear_sub, quad_sub, result_vec)
    n_one = int(np.sum(result_vec))
    n_zero = n_vars - n_one

    if verbose:
        print(f"\n[最终结果]")
        print(f"  变量总数: {n_vars}")
        print(f"  取值 1: {n_one}, 取值 0: {n_zero}")
        print(f"  能量: {energy:.6f}")
        print(f"  常数项: {const_term:.6f}")
        print(f"  总耗时: {t_iter:.2f}s")

    return {
        "n_vars": n_vars,
        "match_rate": None,  # 无精确解可对比
        "energy_gap": None,
        "iter_time": t_iter,
        "params": None,
        "energy": energy,
        "const_term": const_term,
        "n_one": n_one,
        "n_zero": n_zero,
    }


def run_benchmark():
    """
    完整基准测试（v4 主线：动态投票 + 指数增强）:
      - 测试1: 30 变量随机 QUBO（可对比精确解）
      - 测试2: 60 变量 Ising 子问题（~1760 参数）
      - 测试3: 80 变量 Ising 子问题（~3180 参数）

    默认策略: vote_rounds=None（动态计算） + boost_alpha=1.0（指数增强）
    """
    print("╔" + "═" * 58 + "╗")
    print("║" + "  QAOA-in-QAOA 迭代消元法 — 基准测试".center(52) + "║")
    print("║" + "  北京玻色量子科技项目".center(50) + "║")
    print("╚" + "═" * 58 + "╝")

    results = {}

    # ── 测试1: 随机 QUBO（可对比精确解） ──
    r1 = test_random_qubo(n_vars=30, verbose=True)
    results["随机QUBO(30变量)"] = r1

    # ── 测试2: Ising 60 变量 (~1700参数) ──
    r2 = test_ising_subproblem(
        n_vars=60, start_idx=0, penalty=1.0,
        max_qubits=8, verbose=True
    )
    results["Ising子问题(60变量)"] = r2

    # ── 测试3: Ising 80 变量 (~3100参数) ──
    r3 = test_ising_subproblem(
        n_vars=80, start_idx=100, penalty=1.0,
        max_qubits=10, verbose=True
    )
    results["Ising子问题(80变量)"] = r3

    # ── 汇总 ──
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    print(f"{'测试名称':<25s} {'变量':>5s} {'参数':>7s} {'能量':>12s} {'耗时':>7s} {'匹配率':>8s}")
    print("-" * 64)

    for name, r in results.items():
        params_str = f"{r.get('params', 'N/A')}"
        energy_str = f"{r['energy']:.4f}"
        time_str = f"{r['iter_time']:.2f}s"
        match_str = f"{r['match_rate']*100:.1f}%" if r['match_rate'] is not None else "N/A"
        print(f"{name:<25s} {r['n_vars']:>5d} {params_str:>7s} {energy_str:>12s} {time_str:>7s} {match_str:>8s}")

    print("-" * 64)


if __name__ == "__main__":
    run_benchmark()
