# -*- coding: utf-8 -*-
"""
HUBO 经典求解器对比（长时实验，一周量级）
=================================================
不做 QUBO、不做退火类量子模型——在同一份 HUBO 编码
（strict e_K 高阶 + 松弛兜底，不二次化）上对比 4 种经典求解器：

  greedy : 随机多起点最速下降（steepest descent，全变量 ΔE 扫描）
  sa     : 经典单点 Metropolis SA + 几何冷却 + 预算内重启
  tabu   : 禁忌搜索（tenure 随机化 + 停滞重启 + 精英 aspiration）
  ils    : 迭代局部搜索（下降 + 变强度扰动 + 只接受更优）

ΔE 全部 numpy 扁平化（分段 AND 归约），支撑 d20200 类 7 万项实例。

运行管理：
  * 任务队列：(实例 × 规模 × 子问题seed) × 求解器 × 求解器seed
  * 断点续跑：已完成任务从 classic_rows.jsonl 读取并跳过
  * 日志：classic_progress.log（时间戳，每任务 START/END + 进度行）
  * 结果：classic_rows.jsonl（每任务一行 append+flush）
  * CBC 参照：每子问题限时求解一次，缓存到 classic_cbc.json

用法：
  python hubo_classic.py --budget 1200 --smoke      # 冒烟测试
  python hubo_classic.py --budget 1200              # 正式全量（~7 天）
  python hubo_classic.py --status                   # 只打印进度
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# BLAS 线程限制：numpy 的 @/dot 默认按物理核数开线程，多进程并行时会把整机
# 打满（实测每个 worker 占 ~2.5 核，5 个进程就压满 8 逻辑核）。默认单线程，
# 需要单进程吃多核时用环境变量覆盖（必须在 import numpy 之前设置）。
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_hard")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import miplib_sa_test as core                     # noqa: E402
from hubo_build import build_hybrid_hubo          # noqa: E402
from verify_simplex_small import extract_sub      # noqa: E402
from verify_hubo import row_views                 # noqa: E402

DIR = os.path.dirname(os.path.abspath(__file__))
CASES = [
    ("sorrell7",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("f2000",      r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("circ10-3",   r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("d20200",     r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("ex1010-pi",  r"D:\玻色\下三角算法\tests\miplib_run2"),
]
# 扩展目录：--instances 按名选择；t1722 不入（CBC 段错误风险）
EXTRA_CASES = [
    ("ramos3",        r"D:\玻色\下三角算法\tests\miplib_run2"),
    ("supportcase30", r"D:\玻色\下三角算法\tests\miplib_qubo"),
    ("pb-gfrd-pnc",   r"D:\玻色\下三角算法\tests\miplib_run2"),
]
ALL_CASES = CASES + EXTRA_CASES
SIZES = (20, 30, 40, 50, 60, 80)
SUB_SEEDS = (1, 2)
SOLVERS = ("greedy", "sa", "tabu", "ils")
SOLVER_SEEDS = (42, 137)

ROWS_F = os.path.join(DIR, "classic_rows.jsonl")
CBC_F = os.path.join(DIR, "classic_cbc.json")
LOG_F = os.path.join(DIR, "classic_progress.log")


def set_tag(tag):
    """并行 worker 用不同 tag 输出到独立文件，避免写冲突"""
    global ROWS_F, CBC_F, LOG_F
    t = ("_" + tag) if tag else ""
    ROWS_F = os.path.join(DIR, "classic_rows%s.jsonl" % t)
    CBC_F = os.path.join(DIR, "classic_cbc%s.json" % t)
    LOG_F = os.path.join(DIR, "classic_progress%s.log" % t)


def mem_wait(min_free_mb=1500):
    """内存守卫：可用内存低于阈值时等待，防止多进程同时构建大模型 OOM"""
    try:
        import psutil
    except ImportError:
        return
    while psutil.virtual_memory().available < min_free_mb * 1024 ** 2:
        logline("MEMWAIT 可用内存 %.1fGB < %dMB，暂停 2 分钟"
                % (psutil.virtual_memory().available / 1e9, min_free_mb))
        time.sleep(120)


# ══════════════════════════════════════════════════════════════
# HUBO 模型：numpy 扁平化 ΔE
# ══════════════════════════════════════════════════════════════

class HuboModel:
    """
    terms: {(i1<i2<...): coef}
    g_i(x) = Σ_{t∋i} c_t · Π_{j∈t,j≠i} x_j     （翻转 i 的能量增益因子）
    ΔE_i = (1-2x_i) · g_i
    实现要点：
      * 项支撑扁平化 sup / tstarts / tlens / coefs；
        delta_all 用 reduceat 一次算出全部 g_i：
          part1: 项全乘积 P_t=1 时，g_i += c_t（对所有 x_i=1 的支撑变量）
          part2: 项恰有一个零且在 i 处时，g_i += c_t
      * 单变量 g_i 用该变量的 others 扁平数组 + reduceat；
        长度 1 的项贡献常数，预存 var_const_g。
    """

    def __init__(self, terms, const, n_total):
        self.n = n_total
        self.const = float(const)
        keys = sorted(terms.keys())
        nt = len(keys)
        self.coefs = np.array([float(terms[k]) for k in keys],
                              dtype=np.float64)
        self.tlens = np.array([len(k) for k in keys], dtype=np.int64)
        self.tstarts = np.zeros(nt + 1, dtype=np.int64)
        np.cumsum(self.tlens, out=self.tstarts[1:])
        sup = np.empty(int(self.tstarts[-1]), dtype=np.int32)
        for j, k in enumerate(keys):
            sup[self.tstarts[j]:self.tstarts[j + 1]] = k
        self.sup = sup
        self.flat_term = np.repeat(np.arange(nt, dtype=np.int32),
                                   self.tlens)

        # 长度 1 项：常数贡献
        self.var_const_g = np.zeros(n_total)
        for j, k in enumerate(keys):
            if len(k) == 1:
                self.var_const_g[k[0]] += self.coefs[j]

        # 每变量的 (term 列表, others 扁平数组, 分段起点)
        # 注意：长度 1 项只进 var_const_g（delta_all 的 part1/part2 已覆盖它们，
        # 再加 var_const_g 会双计）；per-var 数组必须跳过长度 1 项，
        # 否则空分段使 reduceat 越界。
        self.var_terms = []
        self.others_flat = []
        self.others_starts = []
        for i in range(n_total):
            # 含 i 且长度 >= 2 的项
            hit = self.flat_term[sup == i]
            if hit.size:
                tlist = hit[np.append(True, np.diff(hit) != 0)]
                tlist = tlist[self.tlens[tlist] >= 2]
            else:
                tlist = np.zeros(0, dtype=np.int32)
            if tlist.size == 0:
                self.var_terms.append(np.zeros(0, dtype=np.int64))
                self.others_flat.append(np.zeros(0, dtype=np.int32))
                self.others_starts.append(np.zeros(0, dtype=np.int64))
                continue
            flat = []
            st = []
            for ti in tlist.tolist():
                seg = sup[self.tstarts[ti]:self.tstarts[ti + 1]]
                st.append(len(flat))
                flat.extend(
                    np.delete(seg, np.nonzero(seg == i)[0]).tolist())
            self.var_terms.append(tlist.astype(np.int64))
            self.others_flat.append(np.array(flat, dtype=np.int32))
            self.others_starts.append(np.array(st, dtype=np.int64))

    # ── 评估 ──
    def energy(self, x):
        vals = x[self.sup]
        sums = np.add.reduceat(vals.astype(np.int64), self.tstarts[:-1])
        P = (sums == self.tlens)
        return self.const + float(self.coefs @ P)

    def g_i(self, x, i):
        fl = self.others_flat[i]
        st = self.others_starts[i]
        g = self.var_const_g[i]
        if fl.size:
            prod = np.minimum.reduceat(x[fl], st)
            g += float(self.coefs[self.var_terms[i]] @ prod)
        return g

    def delta_all(self, x):
        """返回全部变量的 ΔE 数组（一次扫描）"""
        vals = x[self.sup]
        v64 = vals.astype(np.int64)
        sums = np.add.reduceat(v64, self.tstarts[:-1])
        zeros = self.tlens - sums
        P = (zeros == 0)
        g = np.zeros(self.n, dtype=np.float64)
        cP = self.coefs * P
        np.add.at(g, self.sup, cP[self.flat_term])
        zm = (zeros == 1)[self.flat_term] & (vals == 0)
        if zm.any():
            np.add.at(g, self.sup[zm], self.coefs[self.flat_term[zm]])
        # 长度 1 项已由 part1/part2 覆盖，不再叠加 var_const_g
        return (1.0 - 2.0 * x) * g


# ══════════════════════════════════════════════════════════════
# 四个经典求解器
# ══════════════════════════════════════════════════════════════

def _newbest(tr, t0, best_E, E, best_x, x):
    if E < best_E - 1e-12:
        tr.append((round(time.time() - t0, 2), float(E)))
        return x.copy(), float(E)
    return best_x, best_E


def solve_greedy(m: HuboModel, budget_s, seed, log=None):
    """随机多起点最速下降：每轮全变量 ΔE 扫描，翻最佳直到局部最优"""
    rng = np.random.RandomState(seed)
    t0 = time.time()
    best_x = np.zeros(m.n, dtype=np.int8)
    best_E = np.inf
    tr = []
    n_restart = n_flip = 0
    while time.time() - t0 < budget_s:
        x = (rng.rand(m.n) < 0.5).astype(np.int8)
        while time.time() - t0 < budget_s:
            d = m.delta_all(x)
            j = int(np.argmin(d))
            if d[j] >= -1e-12:
                break
            x[j] = 1 - x[j]
            n_flip += 1
        E = m.energy(x)
        n_restart += 1
        best_x, best_E = _newbest(tr, t0, best_E, E, best_x, x)
    return dict(best_x=best_x, best_E=best_E, trace=tr,
                n_restart=n_restart, n_flip=n_flip)


def solve_sa(m: HuboModel, budget_s, seed, n_chain=None):
    """经典单点 Metropolis SA：几何冷却 T0→T1，预算内反复重启。
    链长自适应：先实测 g_i 平均耗时，使预算内能容纳 ~20 条链。"""
    rng = np.random.RandomState(seed)
    t0 = time.time()
    T0 = max(float(np.mean(np.abs(m.coefs))) if m.coefs.size else 1.0, 1.0)
    T1 = 1e-6
    # 步耗时标定（随机变量，含高/低度混合）
    xw = (rng.rand(m.n) < 0.5).astype(np.int8)
    tc = time.time()
    for _ in range(10):
        m.g_i(xw, int(rng.randint(m.n)))
    est = max((time.time() - tc) / 10, 1e-6)
    if n_chain is None:
        n_chain = int(np.clip(0.05 * budget_s / est, 1500, 120 * m.n))
    best_x = np.zeros(m.n, dtype=np.int8)
    best_E = np.inf
    tr = []
    n_restart = n_step = n_flip = 0
    while time.time() - t0 < budget_s:
        x = (rng.rand(m.n) < 0.5).astype(np.int8)
        E = m.energy(x)
        bx, bE = x.copy(), E
        for step in range(n_chain):
            if (step & 255) == 0 and time.time() - t0 > budget_s:
                break
            T = T0 * (T1 / T0) ** (step / max(n_chain - 1, 1))
            i = int(rng.randint(m.n))
            g = m.g_i(x, i)
            dE = (1 - 2 * int(x[i])) * g
            if dE <= 0.0 or rng.rand() < np.exp(-dE / max(T, 1e-300)):
                x[i] = 1 - x[i]
                E += dE
                n_flip += 1
                if E < bE - 1e-12:
                    bE = E
                    bx = x.copy()
            n_step += 1
        n_restart += 1
        best_x, best_E = _newbest(tr, t0, best_E, bE, best_x, bx)
    return dict(best_x=best_x, best_E=best_E, trace=tr,
                n_restart=n_restart, n_flip=n_flip, n_step=n_step)


def solve_tabu(m: HuboModel, budget_s, seed, tenure_frac=0.12):
    """禁忌搜索：全变量 ΔE 扫描选最佳非禁忌移动，停滞重启"""
    rng = np.random.RandomState(seed)
    t0 = time.time()
    tenure = max(4, int(m.n * tenure_frac))
    tabu_until = np.full(m.n, -1, dtype=np.int64)
    best_x = np.zeros(m.n, dtype=np.int8)
    best_E = np.inf
    tr = []
    n_restart = n_flip = 0
    clock = 0
    stag = 0
    while time.time() - t0 < budget_s:
        x = (rng.rand(m.n) < 0.5).astype(np.int8)
        E = m.energy(x)
        stag = 0
        while time.time() - t0 < budget_s:
            d = m.delta_all(x)
            allowed = (np.arange(m.n) > tabu_until) | \
                      (E + d < best_E - 1e-12)          # aspiration
            if not allowed.any():
                allowed = np.ones(m.n, dtype=bool)
            da = np.where(allowed, d, np.inf)
            j = int(np.argmin(da))
            if da[j] >= 1e-12:                           # 无改进移动也可执行
                pass
            x[j] = 1 - x[j]
            E += d[j]
            clock += 1
            n_flip += 1
            tabu_until[j] = clock + tenure + \
                int(rng.randint(-tenure // 4, tenure // 4 + 1))
            if E < best_E - 1e-12:
                best_E = E
                best_x = x.copy()
                tr.append((round(time.time() - t0, 2), float(E)))
                stag = 0
            else:
                stag += 1
            if stag > 30 * m.n:                          # 停滞重启
                break
        n_restart += 1
    return dict(best_x=best_x, best_E=best_E, trace=tr,
                n_restart=n_restart, n_flip=n_flip)


def solve_ils(m: HuboModel, budget_s, seed):
    """迭代局部搜索：最速下降 + 变强度扰动（失败加码到 n/2），只接受更优"""
    rng = np.random.RandomState(seed)
    t0 = time.time()

    def descend(x):
        while True:
            d = m.delta_all(x)
            j = int(np.argmin(d))
            if d[j] >= -1e-12:
                return
            x[j] = 1 - x[j]

    x = (rng.rand(m.n) < 0.5).astype(np.int8)
    descend(x)
    best_x = x.copy()
    best_E = m.energy(x)
    tr = [(0.0, best_E)]
    k = max(1, m.n // 10)
    n_restart = n_flip = 0
    while time.time() - t0 < budget_s:
        y = best_x.copy()
        idx = rng.choice(m.n, size=min(k, m.n), replace=False)
        y[idx] = 1 - y[idx]
        descend(y)
        E = m.energy(y)
        n_flip += k
        if E < best_E - 1e-12:
            best_E = E
            best_x = y.copy()
            tr.append((round(time.time() - t0, 2), float(E)))
            k = max(1, m.n // 10)
        else:
            k += max(1, m.n // 20)
            if k > m.n // 2:                     # 彻底重启
                x = (rng.rand(m.n) < 0.5).astype(np.int8)
                descend(x)
                E = m.energy(x)
                if E < best_E - 1e-12:
                    best_E = E
                    best_x = x.copy()
                    tr.append((round(time.time() - t0, 2), float(E)))
                k = max(1, m.n // 10)
                n_restart += 1
    return dict(best_x=best_x, best_E=best_E, trace=tr,
                n_restart=n_restart, n_flip=n_flip)


SOLVER_FN = dict(greedy=solve_greedy, sa=solve_sa,
                 tabu=solve_tabu, ils=solve_ils)


# ══════════════════════════════════════════════════════════════
# 运行管理
# ══════════════════════════════════════════════════════════════

def logline(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    try:
        print(line, flush=True)
    except Exception:
        pass                          # 无控制台（WMI/schtasks 启动）时忽略
    with open(LOG_F, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_done():
    done = set()
    if os.path.exists(ROWS_F):
        with open(ROWS_F, encoding="utf-8") as f:
            for ln in f:
                try:
                    done.add(json.loads(ln)["key"])
                except Exception:
                    pass
    return done


def cbc_ref(sub, views, cache, ckey, max_seconds=60):
    if ckey in cache:
        return cache[ckey]
    # 独立子进程求解：CBC 原生段错误（d20200/ex1010-pi 等）只杀子进程
    name, mv_s, sd_s = ckey.split("|")
    d = dict(ALL_CASES)[name]
    try:
        import subprocess
        out = subprocess.run(
            [sys.executable, os.path.join(DIR, "cbc_worker.py"),
             name, d, mv_s[2:], sd_s[2:]],
            capture_output=True, text=True, timeout=max_seconds + 120)
        line = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
        # 优先取带 __CBCREF__ 前缀的行；退化为"最后一行能解析成 JSON 的行"。
        # 注意不能直接取 line[-1]：miplib_sa_test 在解释器退出时会把
        # Orbit 调试行补打到 stdout 末尾（d20200 mv80 sd4 就是这么挂的）。
        r = None
        for ln in line:
            if ln.startswith("__CBCREF__ "):
                r = json.loads(ln[len("__CBCREF__ "):])
                break
        if r is None:
            for ln in reversed(line):
                try:
                    r = json.loads(ln)
                    break
                except Exception:
                    continue
        if r is None:
            r = dict(obj=None, status="NO_OUTPUT rc=%s" % out.returncode, t=0)
        if r.get("obj") is None and out.returncode != 0:
            r["status"] = "CBC_CRASH rc=%s" % out.returncode
    except Exception as ex:
        r = dict(obj=None, status="ERR:" + repr(ex)[:60], t=0)
    cache[ckey] = r
    with open(CBC_F, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1200.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--tag", default="",
                    help="并行 worker 标识，输出到 classic_*_<tag>.*")
    ap.add_argument("--instances", default="",
                    help="逗号分隔的实例名，空=全部 CASES")
    ap.add_argument("--sizes", default="",
                    help="逗号分隔的规模档，空=默认 SIZES")
    ap.add_argument("--subseeds", default="",
                    help="逗号分隔的子问题种子，空=默认 SUB_SEEDS")
    ap.add_argument("--subs", default="",
                    help="精确指定子问题，格式 name|mv|sd,name|mv|sd,..."
                         "（与 --instances/--sizes/--subseeds 互斥，用于补跑个别子问题）")
    a = ap.parse_args()
    set_tag(a.tag)
    subs_exact = []
    if a.subs:
        for tok in a.subs.split(","):
            tok = tok.strip()
            if not tok:
                continue
            nm, mvs, sds = tok.split("|")
            subs_exact.append((nm.strip(), int(mvs), int(sds)))
    if subs_exact:
        want = {t[0] for t in subs_exact}
        cases = [c for c in ALL_CASES if c[0] in want]
        miss = want - {c[0] for c in cases}
        if miss:
            logline("警告：未知实例 %s（可用：%s）"
                    % (",".join(sorted(miss)),
                       ",".join(c[0] for c in ALL_CASES)))
    elif a.instances:
        want = set(a.instances.split(","))
        cases = [c for c in ALL_CASES if c[0] in want]
        miss = want - {c[0] for c in cases}
        if miss:
            logline("警告：未知实例 %s（可用：%s）"
                    % (",".join(sorted(miss)),
                       ",".join(c[0] for c in ALL_CASES)))
    else:
        cases = list(CASES)
    sizes = tuple(int(s) for s in a.sizes.split(",")) if a.sizes else SIZES
    seeds = tuple(int(s) for s in a.subseeds.split(",")) \
        if a.subseeds else SUB_SEEDS
    if a.status:
        done = load_done()
        if subs_exact:
            n_task = len(subs_exact) * len(SOLVERS) * len(SOLVER_SEEDS)
        else:
            n_task = len(cases) * len(sizes) * len(seeds) \
                * len(SOLVERS) * len(SOLVER_SEEDS)
        print("[%s] 已完成 %d/%d 任务（%s）"
              % (a.tag or "main", len(done), n_task, ROWS_F))
        if os.path.exists(LOG_F):
            print("\n".join(open(LOG_F, encoding="utf-8").read().splitlines()[-5:]))
        return
    budget = 5.0 if a.smoke else a.budget
    if a.smoke:
        sizes = (25,)
        cases = cases[:1]
        seeds = (1,)
    done = load_done()
    cbc_cache = json.load(open(CBC_F, encoding="utf-8")) \
        if os.path.exists(CBC_F) else {}
    n_total_task = 0
    logline("==== 启动：budget=%.0fs smoke=%s 已完成=%d tag=%s 实例=%s "
            "sizes=%s subseeds=%s subs=%s ===="
            % (budget, a.smoke, len(done), a.tag or "main",
               ",".join(c[0] for c in cases),
               ",".join(str(s) for s in sizes),
               ",".join(str(s) for s in seeds),
               a.subs or "-"))
    t_all = time.time()
    for name, d in cases:
        p = os.path.join(d, name + ".mps")
        if not os.path.exists(p):
            logline("跳过（文件缺失）%s" % name)
            continue
        inst_full = core.Instance(name, p)
        if subs_exact:
            plan = [(mv, sd) for (nm, mv, sd) in subs_exact if nm == name]
        else:
            plan = [(mv, sd) for mv in sizes for sd in seeds]
        for mv, sd in plan:
                mem_wait()
                try:
                    sub = extract_sub(inst_full, max_vars=mv, seed=sd)
                    if sub is None:
                        logline("跳过 %s mv%d sd%d（子问题为空）" % (name, mv, sd))
                        continue
                    views = row_views(sub)
                    ckey = "%s|mv%d|sd%d" % (name, mv, sd)
                    ref = cbc_ref(sub, views, cbc_cache, ckey)
                    if ref.get("obj") is None:
                        logline("跳过 %s：CBC 无参照（%s）" % (ckey, ref.get("status")))
                        continue
                    t0 = time.time()
                    hb = build_hybrid_hubo(sub)
                    m = HuboModel(hb["terms"], hb["const"], hb["n_total"])
                    t_model = time.time() - t0
                except Exception as ex:
                    logline("SETUP-ERR %s mv%d sd%d：%s"
                            % (name, mv, sd, repr(ex)[:150]))
                    continue
                logline("SUB %s n=%d m=%d 变量=%d 项=%d 阶max=%d "
                        "模型构建 %.1fs | CBC %.6g (%s)"
                        % (ckey, sub.n, sub.m, hb["n_total"],
                           hb["stats"]["n_terms"], hb["stats"]["deg_max"],
                           t_model, ref["obj"], ref["status"]))
                for solver in SOLVERS:
                    for sseed in SOLVER_SEEDS:
                        key = "%s|%s|s%d" % (ckey, solver, sseed)
                        n_total_task += 1
                        if key in done:
                            continue
                        logline("START %s" % key)
                        t0 = time.time()
                        try:
                            res = SOLVER_FN[solver](m, budget, sseed)
                            x = res["best_x"]
                            xs = np.asarray(x[:sub.n], dtype=np.float64)
                            lhs = sub.lhs_init(xs)
                            nbad = int((sub.viol(lhs) > sub.tol).sum())
                            obj = float(sub.c @ xs) + sub.obj_const
                            row = dict(
                                key=key, name=name, mv=mv, sub_seed=sd,
                                solver=solver, seed=sseed, n=sub.n,
                                rows=sub.m, n_hubo=hb["n_total"],
                                terms=hb["stats"]["n_terms"],
                                deg_max=hb["stats"]["deg_max"],
                                t_build=round(t_model, 1),
                                ref=ref["obj"], t=round(time.time() - t0, 1),
                                E=res["best_E"], obj=obj, nbad=nbad,
                                gap=(obj - ref["obj"]) / max(abs(ref["obj"]),
                                                             1e-9) * 100,
                                n_restart=res["n_restart"],
                                n_flip=res["n_flip"],
                                trace=res["trace"])
                        except Exception as ex:
                            row = dict(key=key, err=repr(ex)[:200])
                        with open(ROWS_F, "a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        done.add(key)
                        if "err" in row:
                            logline("END-ERR %s %s" % (key, row["err"]))
                        else:
                            logline("END %s E=%.8g obj=%.8g 违=%d gap=%+.3f%% "
                                    "重启=%d 翻转=%d t=%.0fs"
                                    % (key, row["E"], row["obj"], row["nbad"],
                                       row["gap"], row["n_restart"],
                                       row["n_flip"], row["t"]))
                        logline("PROGRESS %d 任务完成 | 累计 %.1fh"
                                % (len(done), (time.time() - t_all) / 3600))
    logline("==== 全部任务结束：完成 %d，用时 %.2f 天 ===="
            % (len(done), (time.time() - t_all) / 86400))


if __name__ == "__main__":
    main()
