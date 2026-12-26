"""快速测试 SA-v5"""
import sys, time
sys.path.insert(0, r'D:\玻色\合并退火')
import numpy as np
from sa_iterative_v5 import solve_with_sa_v5

np.random.seed(42)
N = 100
J = np.zeros((N, N))
for i in range(N):
    for j in range(i+1, N):
        if np.random.random() < 0.05:
            J[i, j] = np.random.randn()
J = J + J.T
h = np.random.randn(N) * 0.5

print('测试 SA-v5 (N=%d)...' % N)
t0 = time.time()
s, e, res = solve_with_sa_v5(h, J, verbose=True, max_iter=20, conf_thresh_init=0.95)
t1 = time.time() - t0
print('\n结果: energy=%.4f, 时间=%.2fs, 轮数=%d' % (e, t1, len(res.round_records)))
