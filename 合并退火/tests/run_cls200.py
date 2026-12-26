"""只跑N=200经典SA，充分退火，结果写文件"""
import sys, os, time
# 确保sa_versions目录在sys.path
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
sys.path.insert(0, r'D:\玻色\合并退火')
import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END

RESULT_FILE = r"D:\玻色\合并退火\tests\cls200_result.txt"

def log(msg=""):
    with open(RESULT_FILE, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")
    sys.stderr.write(str(msg) + "\n")
    sys.stderr.flush()

def gen(N, seed=42):
    np.random.seed(seed)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            if np.random.random() < 0.15:
                J[i, j] = np.random.randn()
    J = J + J.T
    h = np.random.randn(N) * 0.4
    return h, J

log("=" * 60)
log("N=200 经典SA 充分退火")
log("=" * 60)

h, J = gen(200, 42)
log(f"问题生成完成: 200变量")

nb = _make_neighbor_list(J)
cfgs = []
for steps in [200*200, 200*500, 200*1000]:  # N*200, N*500, N*1000
    for init in range(5):
        for cool in range(3):
            reheat = steps // 3 if cool == 2 else 0
            cfgs.append({
                'steps': steps, 'init': init, 'cool': cool,
                'reheat': reheat,
                'seed': 42 + init*97 + cool*31 + steps%999,
            })

log(f"共{len(cfgs)}组配置")
best_e = float('inf')
best_bits = None
t0 = time.time()

for i, c in enumerate(cfgs):
    bits, e = _run_sa_single(
        h, nb, SA_T_START, SA_T_END, c['steps'],
        seed=c['seed'], init_mode=c['init'],
        cooling_type=c['cool'], reheat_interval=c['reheat'],
    )
    if e < best_e:
        best_e = e
        best_bits = bits.copy()
    if (i+1) % 5 == 0:
        elapsed = time.time() - t0
        log(f"  进度{i+1}/{len(cfgs)}  最优={best_e:.2f}  耗时={elapsed:.1f}s")

t = time.time() - t0
log(f"\n完成: 能量={best_e:.4f}  耗时={t:.2f}s")
log(f"结果已保存到: {RESULT_FILE}")

# 也保存到统一结果文件
with open(r"D:\玻色\合并退火\tests\all_results.txt", "a", encoding="utf-8") as f:
    f.write(f"N=200, 经典SA(充分退火), energy={best_e:.4f}, time={t:.2f}s\n")
