"""N=2000 实验：经典SA + V6(sub_sa_runs=10)"""
import sys, os, time
sys.path.insert(0, r'D:\玻色\合并退火')
sys.path.insert(0, r'D:\玻色\合并退火\sa_versions')
import numpy as np
from sa_iterative_v1 import _make_neighbor_list, _run_sa_single, SA_T_START, SA_T_END
from sa_iterative_v6 import solve_with_sa_v6

LOG = open(r"D:\玻色\合并退火\tests\n2000_log.txt", "w", encoding="utf-8")
ERR = sys.stderr

def log(msg=""):
    ERR.write(str(msg) + "\n")
    ERR.flush()
    LOG.write(str(msg) + "\n")
    LOG.flush()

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

def cls_sa(h, J):
    N = len(h)
    nb = _make_neighbor_list(J)
    cfgs = []
    for steps in [N * 200]:
        for init in [0, 1, 3]:
            for cool in [0, 2]:
                cfgs.append({'steps': steps, 'init': init, 'cool': cool,
                               'seed': 42+init*97+cool*31, 'reheat': 0})
    cfgs.append({'steps': N*200, 'init': 0, 'cool': 0,
                  'seed': 9999, 'reheat': max(1000, N*5)})
    log(f"经典SA N={N}: {len(cfgs)}组, 步数={cfgs[0]['steps']}")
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
    log(f"经典SA完成: 能量={best_e:.4f}  耗时={t:.2f}s")
    return best_bits, best_e, t

# ═══════════
# 主程序
# ═══════════
log("="*60)
log("N=2000 实验")
log("="*60)

# 生成问题
log("\n【生成问题】")
h, J = gen(2000, seed=42)
log(f"  完成: 2000变量, 密度0.15")

# 经典SA
log("\n【经典SA】")
_, cls_e, cls_t = cls_sa(h, J)

# V6 (sub_sa_runs=10)
log("\n【V6 sub_sa_runs=10】")
t0 = time.time()
v6_bits, v6_e, v6_res = solve_with_sa_v6(
    h, J, verbose=False,
    max_qubits=20, n_repeats=15,
    sub_sa_runs=10, sub_sa_steps=80,
    merge_sa_steps=300, consensus_threshold=0.80,
)
v6_t = time.time() - t0
v6_r = len(v6_res.round_records)
log(f"V6完成: 能量={v6_e:.4f}  耗时={v6_t:.2f}s  轮数={v6_r}")

# 对比
gap = v6_e - cls_e
gap_pct = abs(gap) / (abs(cls_e) + 1e-12) * 100
winner = "V6" if v6_e < cls_e else "经典SA"

log("\n" + "="*60)
log("最终汇总 N=2000")
log("="*60)
log(f"  经典SA: {cls_e:.4f}  ({cls_t:.2f}s)")
log(f"  V6:     {v6_e:.4f}  ({v6_t:.2f}s, {v6_r}轮)")
log(f"  能量差:  {gap:+.4f}  ({gap_pct:.1f}%)")
log(f"  胜者:    {winner}")
log(f"  时间比:  V6/经典 = {v6_t/cls_t:.2f}x")

log("\n结果已保存到 D:\\玻色\\合并退火\\tests\\n2000_log.txt")
LOG.close()
