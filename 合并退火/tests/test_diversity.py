"""快速验证SA多样性是否生效"""
import sys
sys.path.insert(0, r'D:\玻色\合并退火')
import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single

N = 50
np.random.seed(42)
h = np.random.randn(N) * 0.5
J = np.zeros((N, N))
for i in range(N):
    for j in range(i+1, N):
        if np.random.random() < 0.2:
            J[i, j] = np.random.randn()
J = J + J.T

nb = _make_neighbor_list(J)
max_steps = 8000

# 旧方式：固定参数，只换种子
print("=== 旧方式（固定参数，只换种子）===")
results_old = []
for r in range(10):
    bits, e = _run_sa_single(h, nb, 5.0, 0.001, max_steps, seed=42+r*1000,
                             init_mode=0, cooling_type=0, reheat_interval=0)
    results_old.append(bits)
    print("  run %d: E=%.4f bits[:10]=%s" % (r, e, bits[:10]))

# 新方式：多样性
print("\n=== 新方式（多样性）===")
results_new = []
for r in range(10):
    init_mode = r % 5
    cooling_type = r % 3
    reheat = max_steps // 3 if r % 3 == 2 else 0
    ts = 5.0 * (0.7 + 0.6 * ((r * 7919) % 100) / 100.0)
    te = 0.001 * (0.5 + 1.0 * ((r * 6271) % 100) / 100.0)
    ts = max(ts, te * 10)
    bits, e = _run_sa_single(h, nb, ts, te, max_steps, seed=42+r*1000,
                             init_mode=init_mode, cooling_type=cooling_type,
                             reheat_interval=reheat)
    results_new.append(bits)
    print("  run %d: E=%.4f init=%d cool=%d reheat=%d T=%.2f->%.4f bits[:10]=%s" 
          % (r, e, init_mode, cooling_type, reheat, ts, te, bits[:10]))

# 统计多样性
print("\n=== 多样性统计 ===")
for label, results in [("旧方式", results_old), ("新方式", results_new)]:
    # 计算每对运行的hamming距离
    dists = []
    for i in range(len(results)):
        for j in range(i+1, len(results)):
            d = np.sum(results[i] != results[j])
            dists.append(d)
    print("%s: 平均hamming距离=%.1f (范围 %d~%d), 标准差=%.1f" 
          % (label, np.mean(dists), min(dists), max(dists), np.std(dists)))
    
    # 计算每个变量的投票分歧
    disagree_count = 0
    for v in range(N):
        vals = [r[v] for r in results]
        if len(set(vals)) > 1:
            disagree_count += 1
    print("  变量分歧数: %d/%d (%.0f%%)" % (disagree_count, N, disagree_count/N*100))
