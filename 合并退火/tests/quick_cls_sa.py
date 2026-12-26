"""快速经典SA测试：只跑经典SA，输出到stderr（无缓冲）"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END

def log(msg=""):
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

def run_cls(h, J):
    N = len(h)
    nb = _make_neighbor_list(J)
    # 精简配置：3 init x 2 cooling + 1 reheat = 7组
    cfgs = []
    for steps in [N * 100]:
        for init in [0, 1, 3]:
            for cool in [0, 2]:
                cfgs.append({'steps': steps, 'init': init, 'cool': cool,
                               'seed': 42+init*97+cool*31, 'reheat': 0})
    cfgs.append({'steps': N*100, 'init': 0, 'cool': 0,
                  'seed': 9999, 'reheat': max(1000, N*5)})
    log(f"经典SA N={N}: {len(cfgs)}组配置, 步数={cfgs[0]['steps']}")
    best_e = float('inf')
    best_bits = None
    t0 = time.time()
    for i, c in enumerate(cfgs):
        bits, e = _run_sa_single(h, nb, SA_T_START, SA_T_END, c['steps'],
                                     seed=c['seed'], init_mode=c['init'],
                                     cooling_type=c['cool'], reheat_interval=c['reheat'])
        if e < best_e:
            best_e = e
            best_bits = bits.copy()
        if (i+1) % 2 == 0:
            log(f"  进度{i+1}/{len(cfgs)}  最优={best_e:.2f}  耗时={time.time()-t0:.1f}s")
    t = time.time() - t0
    log(f"完成: 能量={best_e:.4f}  耗时={t:.1f}s")
    return best_bits, best_e, t

# ── 运行 ──
log("=" * 50)
log("经典SA测试（充分退火）")
log("=" * 50)

log("\n【N=200】")
h200, J200 = gen(200, 42)
log(f"问题生成完成")
_, e200, t200 = run_cls(h200, J200)
log(f"N=200 结果: 能量={e200:.4f}  时间={t200:.1f}s")

log("\n【N=2000】")
h2k, J2k = gen(2000, 42)
log(f"问题生成完成")
_, e2k, t2k = run_cls(h2k, J2k)
log(f"N=2000 结果: 能量={e2k:.4f}  时间={t2k:.1f}s")

log("\n汇总:")
log(f"  N=200:   能量={e200:.4f}  时间={t200:.1f}s")
log(f"  N=2000:  能量={e2k:.4f}  时间={t2k:.1f}s")

# 保存结果到文件
with open(r"D:\玻色\合并退火\tests\cls_result.txt", "w") as f:
    f.write(f"N=200: energy={e200:.4f} time={t200:.1f}s\n")
    f.write(f"N=2000: energy={e2k:.4f} time={t2k:.1f}s\n")

log("\n结果已保存到 D:\\玻色\\合并退火\\tests\\cls_result.txt")
