"""
QAOA-in-QAOA 迭代消元法 — MindSpore + MindQuantum 实现
======================================================
北京玻色量子科技项目

核心思路：
  1. 将 QUBO 问题表达为 QuboNode 链表图（每个节点含 neighbor 指针）
  2. 每轮把未固定变量洗牌分割成 QAOA 可处理的小组
  3. 多次运行 QAOA，统计投票收敛的变量 → 写入 fixed 值
  4. 消元：固定为 1 的变量 → 边权重叠加到邻居对角线，删除节点
           固定为 0 的变量 → 直接删除
  5. 剩余节点拷贝为新的较小图，继续分割求解
  6. 循环直到全部变量固定或遇对称死锁

数据流：
  QUBO矩阵 → QuboGraph(链表) → 洗牌分组 → MindQuantum QAOA →
  投票统计 → 消元 → 新QuboGraph → ... → 全部固定

作者：57357
框架：MindSpore 2.9.0 + MindQuantum 0.12.0
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix, load_npz

# ── MindSpore / MindQuantum ──────────────────────────────────────────
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, context

from mindquantum.algorithm.nisq.qaoa.qaoa_ansatz import QAOAANsatz
from mindquantum.core.operators import QubitOperator, Hamiltonian
from mindquantum.simulator import Simulator

# ── 配置 ─────────────────────────────────────────────────────────────
ms.set_context(mode=ms.GRAPH_MODE)
ms.set_device("CPU")
ms.set_seed(42)

# QAOA 每个子问题最大 qubit 数（受模拟器/硬件限制）
MAX_QUBITS = 10
# QAOA 电路深度
QAOA_DEPTH = 3
# 每组跑多少次 QAOA（用于投票统计）
VOTE_ROUNDS = 8
# 收敛阈值：变量在 VOTE_ROUNDS 轮中都是同一值的比例
CONSENSUS_THRESHOLD = 0.875  # 即 8 轮中至少 7 轮一致


# ═══════════════════════════════════════════════════════════════════════
# 第一部分：数据结构 — 链表图
# ═══════════════════════════════════════════════════════════════════════

@dataclass(eq=False)
class QuboNode:
    """
    QUBO 变量的节点结构体。

    每个节点代表一个二进制变量 x_i ∈ {0, 1}。
    - diagonal: 目标函数中的线性系数 c_i（即 x_i 的一次项权重）
    - neighbors: dict[QuboNode, float] — 指向邻居节点的指针 + 边权重
                 代表二次项 Q_ij * x_i * x_j
    - value: None=未固定, 0=固定为0, 1=固定为1
    """
    var_id: int                          # 变量编号
    diagonal: float = 0.0                # 线性项系数
    neighbors: Dict["QuboNode", float] = field(default_factory=dict)
    value: Optional[int] = None          # 固定值（None=未固定）
    _prev: Optional["QuboNode"] = None   # 链表前驱
    _next: Optional["QuboNode"] = None   # 链表后继

    @property
    def is_fixed(self) -> bool:
        return self.value is not None

    def fix(self, val: int) -> None:
        """固定此变量为 0 或 1。"""
        if val not in (0, 1):
            raise ValueError(f"只能固定为 0 或 1，收到: {val}")
        self.value = val

    def __repr__(self) -> str:
        status = f"={self.value}" if self.is_fixed else "?"
        return f"Node({self.var_id}{status}, diag={self.diagonal:.3f}, n_neighbors={len(self.neighbors)})"


class QuboGraph:
    """
    QUBO 问题的链表图表达。

    所有 QuboNode 通过双向链表串联，同时用 dict 支持 O(1) 查找。
    邻接关系通过每个节点的 neighbors 字典（指针字典）表达。
    """

    def __init__(self):
        self.nodes: Dict[int, QuboNode] = {}        # var_id -> node
        self._head: Optional[QuboNode] = None        # 链表头
        self._tail: Optional[QuboNode] = None        # 链表尾
        self.unfixed_count: int = 0

    # ── 链表操作 ──────────────────────────────────────────────────
    @staticmethod
    def _link(a: QuboNode, b: QuboNode) -> None:
        """双向链接两个节点。"""
        a._next = b
        b._prev = a

    def _remove_from_list(self, node: QuboNode) -> None:
        """从链表中移除节点，修复前后链接。"""
        if node._prev:
            node._prev._next = node._next
        else:
            self._head = node._next
        if node._next:
            node._next._prev = node._prev
        else:
            self._tail = node._prev

    # ── 构建 ──────────────────────────────────────────────────────
    def add_node(self, var_id: int, diagonal: float = 0.0) -> QuboNode:
        """添加节点到链表末尾。"""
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
        """添加无向边（二次项）到两个节点的 neighbors 字典。"""
        src = self.nodes[src_id]
        dst = self.nodes[dst_id]
        src.neighbors[dst] = src.neighbors.get(dst, 0.0) + weight
        dst.neighbors[src] = dst.neighbors.get(src, 0.0) + weight

    @classmethod
    def from_matrix(cls, linear: np.ndarray, quadratic: np.ndarray) -> "QuboGraph":
        """
        从 QUBO 矩阵构建链表图。

        目标: min Σ c_i x_i + Σ Q_ij x_i x_j
        参数:
          linear:   shape (n,)   线性项系数
          quadratic: shape (n, n) 上三角二次项系数（对角线为0）
        """
        graph = cls()
        n = len(linear)
        for i in range(n):
            graph.add_node(i, diagonal=float(linear[i]))
        for i in range(n):
            for j in range(i + 1, n):
                w = quadratic[i, j]
                if abs(w) > 1e-12:
                    graph.add_edge(i, j, float(w))
        return graph

    @classmethod
    def from_sparse(cls, linear: np.ndarray, quad_sparse: csr_matrix) -> "QuboGraph":
        """从稀疏矩阵构建。"""
        graph = cls()
        n = len(linear)
        for i in range(n):
            graph.add_node(i, diagonal=float(linear[i]))
        coo = quad_sparse.tocoo()
        for i, j, w in zip(coo.row, coo.col, coo.data):
            if i < j and abs(w) > 1e-12:
                graph.add_edge(int(i), int(j), float(w))
        return graph

    # ── 遍历 ──────────────────────────────────────────────────────
    def iter_unfixed(self):
        """遍历链表中所有未固定节点。"""
        cur = self._head
        while cur:
            if not cur.is_fixed:
                yield cur
            cur = cur._next

    def get_unfixed_ids(self) -> List[int]:
        return [n.var_id for n in self.iter_unfixed()]

    # ── 消元：固定变量的影响融入剩余图 ──────────────────────────
    def eliminate_fixed(self, node: QuboNode) -> float:
        """
        消元一个已固定变量。

        - 若 fixed=1: 其 diagonal 加到目标函数常数项，
                      其每条边的权重加到对应邻居的 diagonal
        - 若 fixed=0: 直接丢弃，无贡献

        返回贡献的常数项增量。
        """
        if not node.is_fixed:
            raise ValueError(f"节点 {node.var_id} 尚未固定，无法消元")

        constant_delta = 0.0

        if node.value == 1:
            # 线性项贡献
            constant_delta += node.diagonal
            # 二次项贡献：每条边权重叠加到邻居对角线
            for neighbor, weight in node.neighbors.items():
                if not neighbor.is_fixed:
                    neighbor.diagonal += weight
                else:
                    # 邻居也已固定 → 常数项
                    constant_delta += weight * neighbor.value
                # 从邻居的 neighbors 中删除本节点
                neighbor.neighbors.pop(node, None)

        # 从图中移除
        self._remove_from_list(node)
        self.nodes.pop(node.var_id, None)
        self.unfixed_count -= 1

        return constant_delta

    # ── 拷贝未固定部分，生成新的较小图 ──────────────────────────
    def clone_unfixed(self) -> Tuple["QuboGraph", Dict[int, int]]:
        """
        深拷贝所有未固定节点，构建新的压缩图。

        新图中：
        - 只包含未固定节点
        - 每个节点的 diagonal 已包含固定变量消元后的贡献
        - 返回 (新图, 旧id→新id映射)
        """
        new_graph = QuboGraph()
        old_to_new: Dict[int, int] = {}
        new_id_counter = 0

        # 第一遍：创建所有未固定节点（diagonal 已在 eliminate_fixed 中更新）
        old_unfixed = list(self.iter_unfixed())
        for old_node in old_unfixed:
            new_graph.add_node(new_id_counter, diagonal=old_node.diagonal)
            old_to_new[old_node.var_id] = new_id_counter
            new_id_counter += 1

        # 第二遍：复制未固定节点之间的边
        for old_node in old_unfixed:
            new_src = old_to_new[old_node.var_id]
            for old_neighbor, weight in old_node.neighbors.items():
                if not old_neighbor.is_fixed:
                    new_dst = old_to_new[old_neighbor.var_id]
                    if new_src < new_dst:  # 避免重复加边
                        new_graph.add_edge(new_src, new_dst, weight)

        return new_graph, old_to_new

    # ── 提取子图的 QUBO 矩阵 ─────────────────────────────────────
    def extract_sub_qubo(self, node_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取指定节点集的子 QUBO 矩阵。

        返回 (linear, quadratic) 其中 quadratic 为 (k,k) 上三角。
        注意：此时 diagonal 已包含固定变量的消元贡献。
        """
        k = len(node_ids)
        id_to_idx = {vid: idx for idx, vid in enumerate(node_ids)}
        linear = np.zeros(k)
        quadratic = np.zeros((k, k))

        for vid in node_ids:
            node = self.nodes[vid]
            idx = id_to_idx[vid]
            linear[idx] = node.diagonal
            for neighbor, weight in node.neighbors.items():
                if neighbor.var_id in id_to_idx:
                    j = id_to_idx[neighbor.var_id]
                    if idx < j:
                        quadratic[idx, j] = weight
                    elif j < idx:
                        quadratic[j, idx] = weight

        return linear, quadratic

    def to_dense_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        """将整个图转为密集矩阵（调试用）。"""
        ids = sorted(self.nodes.keys())
        return self.extract_sub_qubo(ids)

    def __repr__(self) -> str:
        fixed = sum(1 for n in self.nodes.values() if n.is_fixed)
        return f"QuboGraph(nodes={len(self.nodes)}, fixed={fixed}, unfixed={self.unfixed_count})"

    def print_state(self, constant: float = 0.0) -> None:
        """打印当前图状态。"""
        print(f"\n{'='*60}")
        print(f"QuboGraph 状态 | 总节点:{len(self.nodes)} 已固定:{sum(1 for n in self.nodes.values() if n.is_fixed)} 未固定:{self.unfixed_count} 常数项:{constant:.3f}")
        print(f"{'='*60}")
        for vid, node in sorted(self.nodes.items()):
            nb_info = ", ".join(f"{nb.var_id}:{w:.2f}" for nb, w in list(node.neighbors.items())[:3])
            if len(node.neighbors) > 3:
                nb_info += f" ... (+{len(node.neighbors)-3})"
            print(f"  [{vid:4d}] fix={node.value} diag={node.diagonal:+.4f}  neighbors: {{{nb_info}}}")
        print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════════════
# 第二部分：MindQuantum QAOA 求解器
# ═══════════════════════════════════════════════════════════════════════


def suggest_qaoa_params(n_qubits: int) -> dict:
    """
    根据子问题的 qubit 数量建议 QAOA 参数。

    不同规模的子问题需要不同的 QAOA 策略：
      - 小规模（n <= 12）：暴力穷举（精确）
      - 中等规模（12 < n <= 16）：中等深度 QAOA
      - 大规模（n > 16）：浅 QAOA 或经典优化器

    返回: {"depth": int, "steps": int, "lr": float, "strategy": str}
    """
    if n_qubits <= 0:
        return {"depth": 0, "steps": 0, "lr": 0.0, "strategy": "trivial"}
    if n_qubits <= 12:
        return {"depth": 0, "steps": 0, "lr": 0.0, "strategy": "bruteforce"}
    if n_qubits <= 16:
        return {"depth": 4, "steps": 300, "lr": 0.03, "strategy": "qaoa"}
    if n_qubits <= 22:
        return {"depth": 2, "steps": 150, "lr": 0.08, "strategy": "qaoa"}
    # 超大规模：浅 QAOA 作为近似
    return {"depth": 1, "steps": 80, "lr": 0.15, "strategy": "qaoa_shallow"}

def qubo_to_ising(linear: np.ndarray, quadratic: np.ndarray) -> Tuple[QubitOperator, float]:
    """
    QUBO → Ising Hamiltonian 转换。

    QUBO: x_i ∈ {0, 1}
          H_QUBO = Σ c_i x_i + Σ Q_ij x_i x_j

    Ising: s_i ∈ {-1, +1}, x_i = (1 - s_i) / 2
           H_Ising = Σ h_i s_i + Σ J_ij s_i s_j + const

    返回 (H_Ising, constant_offset)
    """
    n = len(linear)
    ham = QubitOperator()
    constant = 0.0

    for i in range(n):
        ci = linear[i]
        # 线性项展开: c_i * (1 - s_i)/2
        # 等价于 h_i s_i 项，其中 h_i = -c_i/2
        # 常数项: c_i/2
        ham += QubitOperator(f'Z{i}', -ci / 2.0)
        constant += ci / 2.0

        for j in range(i + 1, n):
            qij = quadratic[i, j]
            if abs(qij) < 1e-12:
                continue
            # x_i x_j = (1 - s_i)(1 - s_j) / 4
            # = (1 - s_i - s_j + s_i s_j) / 4
            # Z_i Z_j 项: qij/4
            ham += QubitOperator(f'Z{i} Z{j}', qij / 4.0)
            # Z_i 线性项: -qij/4
            ham += QubitOperator(f'Z{i}', -qij / 4.0)
            ham += QubitOperator(f'Z{j}', -qij / 4.0)
            constant += qij / 4.0

    return ham, constant


class QAOAOptimizer(nn.Cell):
    """
    MindSpore 可训练 QAOA 单元。

    将 QAOA 电路 + 期望值计算封装为 nn.Cell，
    支持 MindSpore 自动微分和 Adam 优化。
    """

    def __init__(self, hamiltonian: Hamiltonian, n_qubits: int, depth: int):
        super().__init__()
        self.hamiltonian = hamiltonian
        self.n_qubits = n_qubits
        self.depth = depth

        # QAOA 参数：2*depth 个（depth 层，每层 gamma + beta）
        n_params = 2 * depth
        self.params = ms.Parameter(
            Tensor(np.random.uniform(0, np.pi, n_params), dtype=ms.float32),
            name="qaoa_params"
        )

        # 构建 QAOA ansatz
        self.ansatz = QAOAAnsatz(self.hamiltonian, depth)

        # 模拟器
        self.sim = Simulator('mqvector', n_qubits)

    def construct(self):
        """前向传播：返回哈密顿量期望值 <ψ|H|ψ>。"""
        # 从参数构建电路
        gamma_params = self.params[:self.depth]
        beta_params = self.params[self.depth:]

        # 拼接 QAOA 电路: H^⊗n → [exp(-iγH_C) exp(-iβH_B)] × depth
        circ = self.ansatz.circuit
        # 设定参数值
        pr = {}
        for d in range(self.depth):
            pr[f'g{d}'] = float(gamma_params[d].asnumpy())
            pr[f'b{d}'] = float(beta_params[d].asnumpy())

        # 计算期望值
        self.sim.reset()
        self.sim.apply_circuit(circ, pr)
        exp_val = self.sim.get_expectation(self.hamiltonian).real

        return Tensor(exp_val, dtype=ms.float32)


def solve_qubo_mindquantum(
    linear: np.ndarray,
    quadratic: np.ndarray,
    depth: int = QAOA_DEPTH,
    learning_rate: float = 0.05,
    steps: int = 200,
    auto_tune: bool = True,
    verbose: bool = False
) -> Tuple[np.ndarray, float]:
    """
    用 MindQuantum QAOA 求解子 QUBO。
    支持根据 qubit 数量自动调整参数（auto_tune=True）。

    参数:
      linear, quadratic: QUBO 系数矩阵
      depth: QAOA 层数（auto_tune=False 时生效）
      steps: 优化步数（auto_tune=False 时生效）
      learning_rate: 学习率（auto_tune=False 时生效）
      auto_tune: 是否根据 qubit 数量自动调整参数
      verbose: 是否打印优化过程

    返回:
      (best_bitstring, best_energy)
    """
    n = len(linear)
    if n == 0:
        return np.array([], dtype=int), 0.0
    if n == 1:
        e0 = 0.0
        e1 = linear[0]
        return (np.array([0]), e0) if e0 <= e1 else (np.array([1]), e1)

    # ── 自动调参 ──────────────────────────────────────────────
    if auto_tune:
        params = suggest_qaoa_params(n)
        if params["strategy"] == "trivial":
            return np.array([], dtype=int), 0.0
        if params["strategy"] == "bruteforce":
            return solve_qubo_bruteforce(linear, quadratic)
        # 用建议参数覆盖
        depth = params["depth"]
        steps = params["steps"]
        learning_rate = params["lr"]
        if verbose:
            print(f"  [auto] n={n}, strategy={params['strategy']}, "
                  f"depth={depth}, steps={steps}, lr={learning_rate}")

    # ── 转换为 Ising ──────────────────────────────────────────
    ising_op, constant = qubo_to_ising(linear, quadratic)
    hamiltonian = Hamiltonian(ising_op)

    # ── QAOA 优化 ────────────────────────────────────────────
    model = QAOAOptimizer(hamiltonian, n, depth)
    optimizer = nn.Adam(model.trainable_params(), learning_rate=learning_rate)

    def forward_fn():
        return model()

    grad_fn = ops.value_and_grad(forward_fn, grad_position=None,
                                 weights=model.trainable_params())

    best_energy = float('inf')
    best_params = None

    for step in range(steps):
        loss, grads = grad_fn()
        optimizer(grads)

        energy_val = float(loss.asnumpy())
        if energy_val < best_energy:
            best_energy = energy_val
            best_params = model.params.asnumpy().copy()

        if verbose and step % 50 == 0:
            print(f"  QAOA step {step:3d}/{steps}  energy={energy_val:.6f}")

    # ── 采样最优比特串 ───────────────────────────────────────
    if best_params is None:
        best_params = model.params.asnumpy()

    model.params.set_data(Tensor(best_params, dtype=ms.float32))
    gamma_p = best_params[:depth]
    beta_p = best_params[depth:]

    pr = {}
    for d in range(depth):
        pr[f'g{d}'] = float(gamma_p[d])
        pr[f'b{d}'] = float(beta_p[d])

    sim = Simulator('mqvector', n)
    sim.apply_circuit(model.ansatz.circuit, pr)
    state = sim.get_qs()

    probs = np.abs(np.array(state)) ** 2
    best_idx = int(np.argmax(probs))
    best_bits = np.array([(best_idx >> (n - 1 - i)) & 1 for i in range(n)],
                           dtype=int)

    quad_energy = best_bits @ quadratic @ best_bits + linear @ best_bits

    if verbose:
        print(f"  Best: bits={best_bits}  QUBO energy={quad_energy:.6f}")

    return best_bits, quad_energy


def solve_qubo_bruteforce(linear: np.ndarray, quadratic: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    暴力穷举求解小规模 QUBO（n <= 15），用于验证 / 兜底。
    """
    n = len(linear)
    best_energy = float('inf')
    best_bits = None

    for bits_int in range(1 << n):
        bits = np.array([(bits_int >> (n - 1 - i)) & 1 for i in range(n)], dtype=int)
        energy = float(bits @ quadratic @ bits + linear @ bits)
        if energy < best_energy:
            best_energy = energy
            best_bits = bits

    return best_bits, best_energy


# ═══════════════════════════════════════════════════════════════════════
# 第三部分：迭代消元主循环
# ═══════════════════════════════════════════════════════════════════════

def iterative_elimination(
    graph: QuboGraph,
    max_qubits: int = MAX_QUBITS,
    vote_rounds: int = VOTE_ROUNDS,
    consensus_threshold: float = CONSENSUS_THRESHOLD,
    use_bruteforce: bool = True,
    verbose: bool = True
) -> Tuple[Dict[int, int], float]:
    """
    QAOA-in-QAOA 迭代消元主算法。

    关键改进（v2）：每轮做多次不同的随机分割，跨分割积累投票。
    只有那些在不同分割下取值一致的变量才被固定。

    算法流程：
    1. 对未固定节点做 vote_rounds 次不同的随机洗牌+分割
    2. 每次分割 → 各子组独立求解 → 记录投票
    3. 跨分割统计：取值一致的变量 → 写入 fixed → 消元
    4. clone_unfixed() 生成压缩图（已消元固定变量的贡献）
    5. 重复直到全部固定或死锁
    """
    current_graph = graph
    constant_term = 0.0
    all_fixed: Dict[int, int] = {}
    round_num = 0
    id_mapping: Dict[int, int] = {vid: vid for vid in graph.nodes}

    while current_graph.unfixed_count > 0:
        round_num += 1
        unfixed_ids = current_graph.get_unfixed_ids()
        n_unfixed = len(unfixed_ids)

        if verbose:
            print(f"\n{'#'*60}")
            print(f"### 第 {round_num} 轮 | 剩余: {n_unfixed} | 常数项: {constant_term:.3f}")
            print(f"{'#'*60}")

        # ── 多轮随机分割投票 ──
        vote_map: Dict[int, List[int]] = {vid: [] for vid in unfixed_ids}

        for shuffle_idx in range(vote_rounds):
            # 每次重新洗牌 → 不同分组
            shuffled = unfixed_ids.copy()
            random.shuffle(shuffled)
            groups = [shuffled[i:i + max_qubits] for i in range(0, n_unfixed, max_qubits)]

            for group in groups:
                linear_sub, quad_sub = current_graph.extract_sub_qubo(group)

                if len(group) <= 12 and use_bruteforce:
                    bits, _ = solve_qubo_bruteforce(linear_sub, quad_sub)
                else:
                    bits, _ = solve_qubo_mindquantum(linear_sub, quad_sub, verbose=False)

                for idx, vid in enumerate(group):
                    vote_map[vid].append(int(bits[idx]))

            if verbose and shuffle_idx == 0:
                print(f"  分割 {shuffle_idx+1}: {[len(g) for g in groups]} 组")

        if verbose:
            print(f"  完成 {vote_rounds} 次分割投票")

        # ── 跨分割收敛判定 ──
        newly_fixed = []
        still_unfixed_ids = []

        for vid, votes in vote_map.items():
            avg = np.mean(votes)
            if 1.0 - avg >= consensus_threshold:
                newly_fixed.append((vid, 0))
            elif avg >= consensus_threshold:
                newly_fixed.append((vid, 1))
            else:
                still_unfixed_ids.append(vid)

        if verbose:
            print(f"\n  → 本轮固定: {len(newly_fixed)}, 仍悬置: {len(still_unfixed_ids)}")
            for vid, val in newly_fixed[:8]:
                avg = np.mean(vote_map[vid])
                status = "OK" if avg in (0.0, 1.0) else f"~{avg:.2f}"
                print(f"      id={vid:3d} → {val}  ({status})")
            if len(newly_fixed) > 8:
                print(f"      ... 还有 {len(newly_fixed)-8} 个")

        # ── 死锁检测 ──
        if not newly_fixed:
            print(f"\n  [!] 第 {round_num} 轮无新变量收敛 -- 对称死锁！")
            for vid in still_unfixed_ids:
                avg = np.mean(vote_map[vid])
                val = 1 if avg >= 0.5 else 0
                newly_fixed.append((vid, val))
                current_graph.nodes[vid].fix(val)
            break

        # ── 固定 + 消元 ──
        for vid, val in newly_fixed:
            current_graph.nodes[vid].fix(val)
            const_contrib = current_graph.eliminate_fixed(current_graph.nodes[vid])
            constant_term += const_contrib
            all_fixed[id_mapping.get(vid, vid)] = val

        # ── 压缩图 ──
        if current_graph.unfixed_count > 0:
            new_graph, old_to_new = current_graph.clone_unfixed()
            new_id_mapping = {}
            for old_vid, new_vid in old_to_new.items():
                new_id_mapping[new_vid] = id_mapping.get(old_vid, old_vid)
            id_mapping = new_id_mapping
            current_graph = new_graph
            if verbose:
                print(f"  → 新图: {current_graph}")

    if verbose:
        print(f"\n{'='*60}")
        print(f"完成！{round_num} 轮, {len(all_fixed)} 变量, 常数={constant_term:.6f}")
        n_one = sum(1 for v in all_fixed.values() if v == 1)
        print(f"  1: {n_one}, 0: {len(all_fixed)-n_one}")
        print(f"{'='*60}")

    return all_fixed, constant_term


# ═══════════════════════════════════════════════════════════════════════
# 第四部分：约束 → 罚项编码
# ═══════════════════════════════════════════════════════════════════════

class ConstraintEncoder:
    """
    不等式约束 → QUBO 罚项编码器。

    将经典组合优化中的约束转化为 QUBO 目标函数中的二次罚项。
    参考 "约束拆分/" 目录中的分类方法。

    2026-09-11 修正（推导与数值验证见 docs/qubo_inequality_encoding.md）：
      1. add_at_most_one：旧版每对重复加 -P 线性项，零罚点集={全零,全一}
         （含不可行点、漏可行点）；改为纯下三角罚项 P·Σ_{i<j} x_i x_j
      2. add_at_least_one：旧版全零点（不可行）罚 0；"至少选一"在 n>=3 时
         不存在二次精确罚项，改用一元松弛 P·(Σx − Σy − 1)²，
         y 为 n−1 个辅助变量（由本编码器自动分配）
      3. add_linear_constraint：旧版 le/ge 分支未实际引入松弛变量，
         等效按等式惩罚；现按二进制松弛 s=Σ2^k·y_k 正确实现
    """

    def __init__(self, penalty_weight: float = 10.0, n_vars: int = 0):
        """
        penalty_weight: 罚项权重，需足够大以保证约束在最优解中被满足。
        n_vars: 原问题变量总数。使用 add_at_least_one 或 le/ge 线性约束时
                必须提供（辅助变量 id 从 n_vars 起分配，避免与原变量冲突）。
        """
        self.P = penalty_weight
        self._terms: Dict[Tuple[int, ...], float] = {}  # (i,j,...) → coefficient
        self._n_vars = n_vars
        self._aux_next = n_vars      # 辅助变量 id 分配指针
        self.constant = 0.0          # 罚项常数部分（不影响 argmin，仅记录）

    def add_equals_one(self, var_ids: List[int]) -> None:
        """
        多选一约束: Σ x_i = 1
        罚项: P * (Σx_i - 1)² = P * (Σx_i + 2Σ_{i<j} x_i x_j - 2Σx_i + 1)
        简化: 每个 i 加 -P，每对 (i,j) 加 +2P
        （此编码原本就正确，未改动）
        """
        for i in var_ids:
            self._add_linear(i, -self.P)
        for a in range(len(var_ids)):
            for b in range(a + 1, len(var_ids)):
                self._add_quadratic(var_ids[a], var_ids[b], 2 * self.P)
        self.constant += self.P

    def add_at_least_one(self, var_ids: List[int]) -> None:
        """
        至少选一个: Σ x_i >= 1
        罚项: P * (Σx_i − Σy_j − 1)²，y_j 为 n−1 个一元松弛辅助变量。
        零罚点集 = {|x| >= 1}；n=1 退化为线性罚 P*(1−x)。
        注：n>=3 时"至少选一"不存在二次精确罚项，必须引入松弛。
        """
        if not var_ids:
            return
        if len(var_ids) == 1:
            self._add_linear(var_ids[0], -self.P)
            self.constant += self.P
            return
        y_ids = self._alloc_vars(len(var_ids) - 1)
        coeffs = {v: 1.0 for v in var_ids}
        coeffs.update({y: -1.0 for y in y_ids})
        self._add_squared_penalty(coeffs, const=-1.0, weight=self.P)

    def add_at_most_one(self, var_ids: List[int]) -> None:
        """
        至多选一个: Σ x_i <= 1
        罚项: P * Σ_{i<j} x_i·x_j（纯下三角 T(x)，无线性项）。
        零罚点集 = {|x| <= 1}，最小正罚项 = P（恰选两个时）。
        """
        for a in range(len(var_ids)):
            for b in range(a + 1, len(var_ids)):
                self._add_quadratic(var_ids[a], var_ids[b], self.P)

    def add_linear_constraint(
        self,
        coefficients: Dict[int, float],
        sense: str,  # 'eq' | 'le' | 'ge'
        rhs: float,
        slack_bits: int = 3
    ) -> None:
        """
        一般线性约束: Σ c_i x_i <=/=/>= rhs

        eq:     罚项 P * (Σc_i x_i − rhs)²
        le/ge:  二进制松弛 s = Σ_k 2^k·y_k（y_k 为辅助变量，自动分配），
                罚项 P * (Σc_i x_i ± s − rhs)²（le 取 +s，ge 取 −s）
        注意:
          - 松弛值域 [0, 2^slack_bits − 1] 必须覆盖 |Σc x − rhs| 的取值范围
          - 仅对整数系数/右端精确；实数需先定标取整
        """
        if sense not in ('eq', 'le', 'ge'):
            raise ValueError(f"未知约束类型: {sense}")

        coeffs = {i: float(ci) for i, ci in coefficients.items()}
        if sense in ('le', 'ge'):
            s_sign = 1.0 if sense == 'le' else -1.0
            for k in range(slack_bits):
                y = self._alloc_vars(1)[0]
                coeffs[y] = s_sign * (2 ** k)
        self._add_squared_penalty(coeffs, const=-rhs, weight=self.P)

    # ── 内部方法 ──────────────────────────────────────────────────
    def _alloc_vars(self, count: int) -> List[int]:
        """分配 count 个辅助变量 id（从 n_vars 起顺延）。"""
        if self._n_vars <= 0:
            raise ValueError(
                "使用需要辅助变量的约束（add_at_least_one / le / ge）时，"
                "必须以 ConstraintEncoder(n_vars=原问题变量数) 构造")
        ids = list(range(self._aux_next, self._aux_next + count))
        self._aux_next += count
        return ids

    def _recent_aux(self, count: int) -> List[int]:
        """最近一次分配的 count 个辅助变量 id。"""
        return list(range(self._aux_next - count, self._aux_next))


    def _add_squared_penalty(
        self,
        coeffs: Dict[int, float],
        const: float,
        weight: float = 1.0
    ) -> None:
        """
        添加罚项 weight * (Σ_v a_v·z_v + const)²，利用 z² = z：
          线性项   weight * (a_v² + 2·const·a_v)
          二次项   weight * 2·a_v·a_w   (v < w)
          常数     weight * const²  →  累计到 self.constant
        """
        for v, av in coeffs.items():
            self._add_linear(v, weight * (av * av + 2 * const * av))
            for w, aw in coeffs.items():
                if v < w:
                    self._add_quadratic(v, w, weight * 2 * av * aw)
        self.constant += weight * const * const

    def _add_linear(self, var_id: int, coeff: float) -> None:
        key = (var_id,)
        self._terms[key] = self._terms.get(key, 0.0) + coeff

    def _add_quadratic(self, i: int, j: int, coeff: float) -> None:
        if i == j:
            self._add_linear(i, coeff)
        else:
            a, b = (i, j) if i < j else (j, i)
            key = (a, b)
            self._terms[key] = self._terms.get(key, 0.0) + coeff

    def to_qubo(self, n_vars: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        输出 QUBO 矩阵。尺寸 = max(n_vars, 已分配的辅助变量总数)，
        未指定 n_vars 时自动包含全部辅助变量。
        """
        size = max(n_vars or 0, self._aux_next)
        if self._terms:
            size = max(size, max(max(k) for k in self._terms) + 1)
        linear = np.zeros(size)
        quadratic = np.zeros((size, size))
        for key, coeff in self._terms.items():
            if len(key) == 1:
                linear[key[0]] += coeff
            elif len(key) == 2:
                i, j = key
                if i < j:
                    quadratic[i, j] += coeff
                else:
                    quadratic[j, i] += coeff
        return linear, quadratic


# ═══════════════════════════════════════════════════════════════════════
# 第五部分：MPS 数据加载器
# ═══════════════════════════════════════════════════════════════════════

def load_mps_problem(mps_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    从 MPS 文件加载线性规划问题，转为 QUBO 近似。

    MPS 是经典 LP 格式，需要转为二进制变量的 QUBO。
    这里做简化转换：假设变量已离散化为二进制。
    """
    try:
        import pysmps
        prob = pysmps.load_mps(mps_path)
        linear = prob["obj"].toarray().flatten()
        # MPS 通常不含二次项，用约束矩阵的 A^T A 近似
        A = prob["A"].toarray()
        quadratic = A.T @ A * 0.01  # 缩放到合理范围
        return linear, quadratic
    except ImportError:
        print("[!] pysmps 未安装，尝试从 npz 加载...")
        return None, None


def load_from_npz(npz_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    从项目的 npz 文件加载稀疏矩阵。

    A_constraint*.npz: 约束矩阵
    A_obj*.npz: 目标函数矩阵
    """
    import glob as _glob
    import os as _os

    constraint_files = sorted(_glob.glob(_os.path.join(npz_dir, "A_constraint*.npz")))
    obj_files = sorted(_glob.glob(_os.path.join(npz_dir, "A_obj*.npz")))

    constraints = [load_npz(f) for f in constraint_files]
    objectives = [load_npz(f) for f in obj_files]

    if constraints and objectives:
        A = constraints[0]
        Q = objectives[0]
        linear = Q.diagonal()
        return linear.toarray().flatten(), Q.toarray(), A.toarray(), np.array([])

    return None, None, None, None


# ═══════════════════════════════════════════════════════════════════════
# 第六部分：演示 & 测试
# ═══════════════════════════════════════════════════════════════════════

def demo_small() -> None:
    """小规模演示：10 变量随机 QUBO + 约束。"""
    print("=" * 60)
    print("QAOA-in-QAOA 迭代消元法 — 小规模演示")
    print("=" * 60)

    np.random.seed(42)
    random.seed(42)

    n_vars = 16
    # 随机 QUBO
    linear = np.random.randn(n_vars) * 0.5
    quadratic = np.random.randn(n_vars, n_vars) * 0.3
    quadratic = np.triu(quadratic, 1)
    quadratic = quadratic + quadratic.T

    # 添加约束罚项（n_vars 必传：辅助松弛变量 id 从 n_vars 起分配）
    encoder = ConstraintEncoder(penalty_weight=8.0, n_vars=n_vars)
    # 约束：前4个变量至少选1个（自动引入 3 个辅助松弛变量）
    encoder.add_at_least_one([0, 1, 2, 3])
    # 约束：变量5-8至多选1个
    encoder.add_at_most_one([5, 6, 7, 8])
    c_linear, c_quad = encoder.to_qubo()
    n_total = len(c_linear)
    if n_total > n_vars:  # 扩容以容纳辅助变量（初始值 0 = 松弛空闲）
        pad = n_total - n_vars
        linear = np.concatenate([linear, np.zeros(pad)])
        quadratic = np.block([
            [quadratic, np.zeros((n_vars, pad))],
            [np.zeros((pad, n_vars)), np.zeros((pad, pad))],
        ])
    linear += c_linear
    quadratic += c_quad

    # 构建图
    graph = QuboGraph.from_matrix(linear, quadratic)
    graph.print_state()

    # 暴力穷举求精确解（用于对比）
    exact_bits, exact_energy = solve_qubo_bruteforce(linear, quadratic)
    print(f"\n精确解（暴力穷举）: energy={exact_energy:.6f}")
    print(f"  bits: {exact_bits}")

    # 迭代消元（多轮分割，模拟 QAOA-in-QAOA）
    t0 = time.time()
    result, const_term = iterative_elimination(
        graph,
        max_qubits=5,          # 更小的组 → 更多轮
        vote_rounds=12,        # 每轮更多次投票
        consensus_threshold=0.75,  # 需要 9/12 一致才固定
        verbose=True
    )
    elapsed = time.time() - t0

    # 对比
    result_vec = np.array([result.get(i, 0) for i in range(n_vars)])
    match = np.sum(result_vec == exact_bits)
    match_idx = np.where(result_vec == exact_bits)[0]
    mismatch_idx = np.where(result_vec != exact_bits)[0]
    print(f"\n结果对比:")
    print(f"  迭代消元: {result_vec}")
    print(f"  暴力穷举: {exact_bits}")
    print(f"  匹配: {list(match_idx)}")
    if len(mismatch_idx) > 0:
        print(f"  不匹配: {list(mismatch_idx)}")
    print(f"  匹配率: {match}/{n_vars} = {match/n_vars*100:.1f}%")
    print(f"  耗时: {elapsed:.2f}s")
    print(f"  常数项: {const_term:.6f}")

    # 计算目标函数值的对比
    iter_energy = result_vec @ quadratic @ result_vec + linear @ result_vec
    print(f"\n目标函数值:")
    print(f"  迭代消元: {iter_energy:.6f}")
    print(f"  暴力穷举: {exact_energy:.6f}")
    print(f"  差距: {iter_energy - exact_energy:.6f}")


def demo_from_npz() -> None:
    """从项目 npz 文件加载大规模问题并求解。"""
    print("\n" + "=" * 60)
    print("从项目数据加载...")
    print("=" * 60)

    import os as _os
    npz_dir = _os.path.dirname(_os.path.abspath(__file__))
    linear, quad_dense, A, _ = load_from_npz(npz_dir)

    if linear is None:
        print("[!] 未找到 npz 文件，请确保 A_constraint*.npz 和 A_obj*.npz 在目录中")
        return

    n = len(linear)
    print(f"加载: {n} 变量, 约束矩阵 {A.shape if A is not None else 'N/A'}")

    # 截取前 50 个变量做演示
    n_sample = min(n, 50)
    linear_sample = linear[:n_sample]
    quad_sample = quad_dense[:n_sample, :n_sample]

    graph = QuboGraph.from_matrix(linear_sample, quad_sample)
    graph.print_state()

    result, const_term = iterative_elimination(
        graph,
        max_qubits=MAX_QUBITS,
        vote_rounds=VOTE_ROUNDS,
        verbose=True
    )

    print(f"\n结果: {len(result)} 变量已固定, 常数项={const_term:.6f}")


# ═══════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    demo_small()
    # demo_from_npz()  # 取消注释以加载真实数据
