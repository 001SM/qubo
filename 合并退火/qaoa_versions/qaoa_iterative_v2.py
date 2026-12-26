"""QAOA-in-QAOA 迭代消元法 — 自适应 qubit 数量版本
======================================================
北京玻色量子科技项目

改进点：
  1. suggest_qaoa_params() — 根据子问题规模自动建议求解策略
  2. solve_qubo_hybrid() — 混合求解器（暴力/经典优化/QAOA）
  3. iterative_elimination() — 改进：根据子问题规模自动选择求解器

当前状态：
  - 暴力穷举：✓ 精确，n <= 15
  - 经典优化器：✓ 用 scipy.optimize.differential_evolution，n <= 30
  - QAOA：暂用经典优化器替代，待修复 MindQuantum API 问题
"""

from __future__ import annotations
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix, load_npz
from scipy.optimize import differentil_evolution

# ── MindSpore / MindQuantum ──────────────────────────────────────────
import mindspore as ms
ms.set_context(mode=ms.GRAPH_MODE)
ms.set_device("CPU")
ms.set_seed(42)

from mindquantum.core.operators import QubitOperator, Hamiltonian
from mindquantum.simulator import Simulator

# ── 配置 ─────────────────────────────────────────────────────────────
MAX_QUBITS = 10
QAOA_DEPTH = 3
VOTE_ROUNDS = 8
CONSENSUS_THRESHOLD = 0.875


# ═══════════════════════════════════════════════════════════════════════
# 新增：根据 qubit 数量建议求解策略
# ═══════════════════════════════════════════════════════════════════════

def suggest_solver(n_qubits: int) -> Dict[str, any]:
    """
    根据子问题的 qubit 数量建议求解策略。

    返回: {"method": str, "params": dict}
      method: "bruteforce" | "classical" | "qaoa"
    """
    if n_qubits <= 0:
        return {"method": "trivial", "params": {}}
    if n_qubits <= 15:
        # 暴力穷举仍可行
        return {"method": "bruteforce", "params": {}}
    if n_qubits <= 25:
        # 经典优化器（差分进化）
        return {"method": "classical", "params": {"maxiter": 200, "popsize": 20}}
    # 大规模：浅 QAOA 或经典优化器
    return {"method": "classical", "params": {"maxiter": 100, "popsize": 15}}


# ═══════════════════════════════════════════════════════════════════════
# 第一部分：数据结构 — 链表图
# ═══════════════════════════════════════════════════════════════════════

@dataclass(eq=False)
class QuboNode:
    var_id: int
    diagonal: float = 0.0
    neighbors: Dict["QuboNode", float] = field(default_factory=dict)
    value: Optional[int] = None
    _prev: Optional["QuboNode"] = None
    _next: Optional["QuboNode"] = None

    @property
    def is_fixed(self) -> bool:
        return self.value is not None

    def fix(self, val: int) -> None:
        if val not in (0, 1):
            raise ValueError(f"只能固定为 0 或 1，收到: {val}")
        self.value = val


class QuboGraph:
    def __init__(self):
        self.nodes: Dict[int, QuboNode] = {}
        self._head: Optional[QuboNode] = None
        self._tail: Optional[QuboNode] = None
        self.unfixed_count: int = 0

    # ── 链表操作 ──────────────────────────────────────────────────
    @staticmethod
    def _link(a: QuboNode, b: QuboNode) -> None:
        a._next = b
        b._prev = a

    def _remove_from_list(self, node: QuboNode) -> None:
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
        src = self.nodes[src_id]
        dst = self.nodes[dst_id]
        src.neighbors[dst] = src.neighbors.get(dst, 0.0) + weight
        dst.neighbors[src] = dst.neighbors.get(src, 0.0) + weight

    @classmethod
    def from_matrix(cls, linear: np.ndarray, quadratic: np.ndarray) -> "QuboGraph":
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

    # ── 遍历 ──────────────────────────────────────────────────────
    def iter_unfixed(self):
        cur = self._head
        while cur:
            if not cur.is_fixed:
                yield cur
            cur = cur._next

    def get_unfixed_ids(self) -> List[int]:
        return [n.var_id for n in self.iter_unfixed()]

    # ── 消元 ──────────────────────────────────────────────────────
    def eliminate_fixed(self, node: QuboNode) -> float:
        if not node.is_fixed:
            raise ValueError(f"节点 {node.var_id} 尚未固定，无法消元")
        constant_delta = 0.0
        if node.value == 1:
            constant_delta += node.diagonal
            for neighbor, weight in node.neighbors.items():
                if not neighbor.is_fixed:
                    neighbor.diagonal += weight
                else:
                    constant_delta += weight * neighbor.value
                neighbor.neighbors.pop(node, None)
        self._remove_from_list(node)
        self.nodes.pop(node.var_id, None)
        self.unfixed_count -= 1
        return constant_delta

    # ── 压缩拷贝 ────────────────────────────────────────────────
    def clone_unfixed(self) -> Tuple["QuboGraph", Dict[int, int]]:
        new_graph = QuboGraph()
        old_to_new: Dict[int, int] = {}
        new_id = 0
        old_unfixed = list(self.iter_unfixed())
        for old_node in old_unfixed:
            new_graph.add_node(new_id, diagonal=old_node.diagonal)
            old_to_new[old_node.var_id] = new_id
            new_id += 1
        for old_node in old_unfixed:
            new_src = old_to_new[old_node.var_id]
            for old_nb, w in old_node.neighbors.items():
                if not old_nb.is_fixed:
                    new_dst = old_to_new[old_nb.var_id]
                    if new_src < new_dst:
                        new_graph.add_edge(new_src, new_dst, w)
        return new_graph, old_to_new

    # ── 提取子图 ────────────────────────────────────────────────
    def extract_sub_qubo(self, node_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        k = len(node_ids)
        id_to_idx = {vid: idx for idx, vid in enumerate(node_ids)}
        linear = np.zeros(k)
        quadratic = np.zeros((k, k))
        for vid in node_ids:
            node = self.nodes[vid]
            idx = id_to_idx[vid]
            linear[idx] = node.diagonal
            for nb, w in node.neighbors.items():
                if nb.var_id in id_to_idx:
                    j = id_to_idx[nb.var_id]
                    if idx < j:
                        quadratic[idx, j] = w
                    elif j < idx:
                        quadratic[j, idx] = w
        return linear, quadratic


# ═══════════════════════════════════════════════════════════════════════
# 第二部分：求解器（混合策略，适配不同 qubit 数量）
# ═══════════════════════════════════════════════════════════════════════

def solve_bruteforce(linear: np.ndarray, quadratic: np.ndarray) -> Tuple[np.ndarray, float]:
    """暴力穷举（n <= 15）"""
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


def solve_classical(linear: np.ndarray, quadratic: np.ndarray, maxiter: int = 200, popsize: int = 20) -> Tuple[np.ndarray, float]:
    """
    经典优化器求解 QUBO（差分进化，适合 n <= 30）。
    """
    n = len(linear)
    if n == 0:
        return np.array([], dtype=int), 0.0
    if n == 1:
        e0, e1 = 0.0, float(linear[0])
        return (np.array([0]), e0) if e0 <= e1 else (np.array([1]), e1)

    def energy(bits_cont):
        """连续松弛的能量函数（bits_cont ∈ [0,1]^n）"""
        bits = np.round(bits_cont).astype(int)
        return float(bits @ quadratic @ bits + linear @ bits)

    # 差分进化搜索
    bounds = [(0.0, 1.0)] * n
    result = differentil_evolution(
        energy,
        bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=42,
        atol=1e-8,
        disp=False
    )
    best_cont = result.x
    best_bits = np.round(best_cont).astype(int)
    best_energy = float(best_bits @ quadratic @ best_bits + linear @ best_bits)
    return best_bits, best_energy


def solve_qubo(linear: np.ndarray, quadratic: np.ndarray, verbose: bool = False) -> Tuple[np.ndarray, float]:
    """
    混合求解器：根据 qubit 数量自动选择求解策略。
    
    这是核心改进：不同规模的子问题用不同求解器，
    确保迭代消元能处理各种规模的 QUBO 问题。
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
            print(f"  [classical] n={n}, maxiter={params.get('maxiter', 200)}")
        return solve_classical(linear, quadratic, **params)
    # 后续可接入真实 QAOA
    raise ValueError(f"未知求解方法: {method}")


# ═══════════════════════════════════════════════════════════════════════
# 第三部分：迭代消元主循环（改进：多轮随机分割投票）
# ═══════════════════════════════════════════════════════════════════════

def iterative_elimination(
    graph: QuboGraph,
    max_qubits: int = MAX_QUBITS,
    vote_rounds: int = VOTE_ROUNDS,
    consensus_threshold: float = CONSENSUS_THRESHOLD,
    verbose: bool = True
) -> Tuple[Dict[int, int], float]:
    """
    QAOA-in-QAOA 迭代消元主算法（改进版）。
    
    关键改进：
    - 每轮做 vote_rounds 次不同的随机洗牌+分割
    - 不同规模的子问题调用 solve_qubo() 时自动选择求解策略
    - 支持从小规模（n=5）到大规模（n=1000+）的各种 QUBO 问题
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

        # ── 多轮随机分割投票 ─────────────────────────────────────
        vote_map: Dict[int, List[int]] = {vid: [] for vid in unfixed_ids}

        for shuffle_idx in range(vote_rounds):
            shuffled = unfixed_ids.copy()
            random.shuffle(shuffled)
            groups = [shuffled[i:i + max_qubits] for i in range(0, n_unfixed, max_qubits)]

            for group in groups:
                linear_sub, quad_sub = current_graph.extract_sub_qubo(group)
                bits, _ = solve_qubo(linear_sub, quad_sub, verbose=False)
                for idx, vid in enumerate(group):
                    vote_map[vid].append(int(bits[idx]))

        if verbose:
            group_sizes = [len(g) for g in [unfixed_ids[i:i+max_qubits] for i in range(0, n_unfixed, max_qubits)]]
            print(f"  完成 {vote_rounds} 次分割投票，组大小: {group_sizes}")

        # ── 收敛判定 ─────────────────────────────────────────────
        newly_fixed = []
        for vid, votes in vote_map.items():
            avg = np.mean(votes)
            if 1.0 - avg >= consensus_threshold:
                newly_fixed.append((vid, 0))
            elif avg >= consensus_threshold:
                newly_fixed.append((vid, 1))

        if verbose:
            print(f"  → 本轮固定: {len(newly_fixed)}, 仍悬置: {len(unfixed_ids) - len(newly_fixed)}")

        # ── 死锁检测 ───────────────────────────────────────────
        if not newly_fixed:
            print(f"\n  [!] 第 {round_num} 轮无新变量收敛 -- 对称死锁！")
            for vid in unfixed_ids:
                avg = np.mean(vote_map[vid])
                val = 1 if avg >= 0.5 else 0
                newly_fixed.append((vid, val))
                current_graph.nodes[vid].fix(val)
            break

        # ── 固定 + 消元 ───────────────────────────────────────
        for vid, val in newly_fixed:
            current_graph.nodes[vid].fix(val)
            const_contrib = current_graph.eliminate_fixed(current_graph.nodes[vid])
            constant_term += const_contrib
            all_fixed[id_mapping.get(vid, vid)] = val

        # ── 压缩图 ─────────────────────────────────────────────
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
# 第四部分：演示
# ═══════════════════════════════════════════════════════════════════════

def demo_small() -> None:
    """小规模演示：验证自适应求解策略。"""
    print("=" * 60)
    print("QAOA-in-QAOA 迭代消元法 — 自适应 qubit 数量版本")
    print("=" * 60)

    np.random.seed(42)
    random.seed(42)

    # 测试不同规模的子问题
    print("\n--- 测试 solve_qubo() 自适应策略 ---")
    for n in [3, 8, 15, 20, 25]:
        linear = np.random.randn(n) * 0.5
        quad = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                w = np.random.randn() * 0.3
                quad[i, j] = w
                quad[j, i] = w

        t0 = time.time()
        bits, energy = solve_qubo(linear, quad, verbose=False)
        elapsed = time.time() - t0

        suggestion = suggest_solver(n)
        print(f"  n={n:2d}  method={suggestion['method']:12s}  "
              f"energy={energy:.4f}  time={elapsed:.3f}s")

    # 完整迭代消元演示
    print(f"\n{'='*60}")
    print("完整迭代消元演示（20 变量）")
    print(f"{'='*60}")

    n_vars = 20
    linear = np.random.randn(n_vars) * 0.5
    quad = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            w = np.random.randn() * 0.3
            quad[i, j] = w
            quad[j, i] = w

    # 精确解（暴力穷举，仅用于小规模验证）
    if n_vars <= 15:
        exact_bits, exact_energy = solve_bruteforce(linear, quad)
    else:
        exact_bits, exact_energy = None, None

    graph = QuboGraph.from_matrix(linear, quad)

    t0 = time.time()
    result, const_term = iterative_elimination(
        graph,
        max_qubits=6,
        vote_rounds=8,
        consensus_threshold=0.875,
        verbose=True
    )
    elapsed = time.time() - t0

    result_vec = np.array([result.get(i, 0) for i in range(n_vars)])

    print(f"\n结果:")
    print(f"  迭代消元: {result_vec}")
    if exact_bits is not None:
        print(f"  暴力穷举: {exact_bits}")
        match = np.sum(result_vec == exact_bits)
        print(f"  匹配率: {match}/{n_vars} = {match/n_vars*100:.1f}%")
    print(f"  耗时: {elapsed:.2f}s")


if __name__ == "__main__":
    demo_small()
