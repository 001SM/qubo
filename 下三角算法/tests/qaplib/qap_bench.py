# -*- coding: utf-8 -*-
"""
QAPLIB 认证难题 × 经典求解器对比（HUBO，不二次化）
=================================================
参照 = QAPLIB 官方认证最优值（OPT），不依赖 CBC。

罚权标定（2026-09-27 修复）：
    λ = max_{i,j}(Σ_k|A_ik|·Σ_l|B_jl|)   （qap_hubo.lam_rule）
  旧规则 λ=2·cmax 少了 n 因子 → 12/17 实例的 HUBO 全局最优落在不可行点上。
  跑前 preflight 自检（全零点 / 丢 1 格 / 随机扰动点均不得优于 OPT），
  不通过直接拒绝起跑。

两种求解器族（同一份 HUBO、同一能量口径，都跑便于对照）：
  · perm：排列多面体上的结构感知局部搜索（可行初始化 + swap 邻域）
          —— 单点翻转在本套 one-hot 罚项下必须穿过不可行中间态，实测进不去
  · hubo：通用 HUBO 求解器（随机点起步 + 单点翻转，即首轮口径）作为对照

用法：
  python qap_bench.py                     # 正式跑（断点续跑），默认两族
  python qap_bench.py --modes perm
  python qap_bench.py --budget 300 --tag w1
  python qap_bench.py --smoke
  python qap_bench.py --status
日志：qap_progress.log；结果：qap_rows.jsonl（增量）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# BLAS 线程限制（同 hubo_classic）：多进程并行时默认单线程，避免每进程被
# BLAS 拉成多线程把整机打满；须在 import numpy 之前设置。
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, r"D:\玻色\下三角算法\tests\miplib_qubo")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hubo_classic import HuboModel, SOLVER_FN      # noqa: E402
from qap_hubo import (INSTANCES, QAP_DIR, build_qap_hubo, lam_rule,   # noqa
                      parse_dat, feasible_rows, qap_obj, preflight,
                      sln_perm)
from qap_solvers import QAP_SOLVER_FN              # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DIR = os.path.dirname(os.path.abspath(__file__))
ROWS_F = os.path.join(DIR, "qap_rows.jsonl")
LOG_F = os.path.join(DIR, "qap_progress.log")


def set_tag(tag):
    """并行 worker 用不同 tag 输出到独立文件，避免写冲突"""
    global ROWS_F, LOG_F
    t = ("_" + tag) if tag else ""
    ROWS_F = os.path.join(DIR, "qap_rows%s.jsonl" % t)
    LOG_F = os.path.join(DIR, "qap_progress%s.log" % t)


SOLVERS = ("greedy", "sa", "tabu", "ils")
SOLVER_SEEDS = (42, 137)
MODES = ("perm", "hubo")
ORDER = sorted(INSTANCES, key=lambda nm: (int(''.join(
    c for c in nm if c.isdigit())), nm))            # 按 n 升序


def logline(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    with open(LOG_F, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_done():
    done = set()
    if os.path.exists(ROWS_F):
        for ln in open(ROWS_F, encoding="utf-8"):
            try:
                done.add(json.loads(ln)["key"])
            except Exception:
                pass
    return done


def mem_wait(min_free_mb=1500):
    try:
        import psutil
        while psutil.virtual_memory().available < min_free_mb * 1024 ** 2:
            logline("MEMWAIT 可用内存 %.1fGB，暂停 2 分钟"
                    % (psutil.virtual_memory().available / 1e9))
            time.sleep(120)
    except ImportError:
        pass


def perm_of_x(x, n):
    return np.array([int(np.argmax(x[i * n:(i + 1) * n]))
                     for i in range(n)], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=600.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--tag", default="",
                    help="并行 worker 标识，输出 qap_*_<tag>.*")
    ap.add_argument("--instances", default="",
                    help="逗号分隔实例名，空=全部")
    ap.add_argument("--modes", default="perm,hubo",
                    help="求解器族：perm（结构感知）/ hubo（通用对照）")
    ap.add_argument("--no-preflight", action="store_true",
                    help="跳过 λ 自检（默认必跑，不通过拒跑）")
    ap.add_argument("--label", default="",
                    help="给本批结果打标签（写进 key，如 deep/wide），"
                         "以便与既有结果共存而不互相覆盖")
    a = ap.parse_args()
    set_tag(a.tag)
    modes = tuple(m for m in a.modes.split(",") if m)
    for m in modes:
        if m.split("@")[0] not in MODES:
            logline("警告：未知求解器族 %s" % m)
    modes = tuple(m for m in modes if m.split("@")[0] in MODES)

    def mode_key(m):
        return m if not a.label else "%s@%s" % (m, a.label)
    if a.instances:
        want = [s for s in a.instances.split(",") if s]
        miss = [s for s in want if s not in INSTANCES]
        if miss:
            logline("警告：未知实例 %s（可用：%s）"
                    % (",".join(miss), ",".join(ORDER)))
        names = [s for s in ORDER if s in set(want)]
    else:
        names = ORDER
    if a.status:
        done = load_done()
        n_task = len(ORDER) * len(MODES) * len(SOLVERS) * len(SOLVER_SEEDS)
        print("已完成 %d/%d 任务（%s）" % (len(done), n_task, ROWS_F))
        if os.path.exists(LOG_F):
            print("\n".join(open(LOG_F, encoding="utf-8").read().splitlines()[-5:]))
        return
    budget = 5.0 if a.smoke else a.budget
    if a.smoke and not a.instances:
        names = names[:1]
    done = load_done()
    logline("==== QAP 启动：budget=%.0fs 已完成=%d tag=%s 族=%s label=%s "
            "实例=%s ===="
            % (budget, len(done), a.tag or "main", ",".join(modes),
               a.label or "-", ",".join(names)))
    t_all = time.time()
    for name in names:
        opt = INSTANCES[name]
        n, A, B = parse_dat(os.path.join(QAP_DIR, name + ".dat"))
        mem_wait()
        t0 = time.time()
        try:
            lam = lam_rule(A, B, opt)
            hb = build_qap_hubo(A, B, lam=lam)
            m = HuboModel(hb["terms"], hb["const"], hb["n_total"])
            t_build = time.time() - t0
        except Exception as ex:
            logline("SETUP-ERR %s：%s" % (name, repr(ex)[:150]))
            continue
        logline("SUB %s n=%d 变量=%d 项=%d λ=%.6g OPT=%.6g 构建%.1fs"
                % (name, n, hb["n_total"], hb["stats"]["n_terms"],
                   hb["lam"], opt, t_build))
        if not a.no_preflight:
            try:
                pf_ok, pf = preflight(A, B, m, sln_perm(name, A, B),
                                      hb["lam"], hb["n_total"],
                                      n_sample=80, seed=1)
            except Exception as ex:
                logline("SETUP-ERR %s preflight：%s" % (name, repr(ex)[:150]))
                continue
            logline("PREFLIGHT %s %s | E(π*)=%.8g（OPT=%.8g）E(0)=%.4g(%.2fx) "
                    "丢1格最小=%.6g(%.3fx) 不可行采样坏=%d/%d 可行采样=%d 坏=%d"
                    % (name, "通过" if pf_ok else "失败", pf["E_opt"], opt,
                       pf["E_zero"], pf["E_zero"] / opt, pf["drop1_min"],
                       pf["drop1_min"] / opt, pf["samp_bad"], 80,
                       pf["samp_feas"], pf["samp_feas_bad"]))
            if not pf_ok:
                logline("SKIP %s：λ 自检不通过，拒绝起跑" % name)
                continue
        ctx = dict(n=n, n_total=hb["n_total"], A=A, B=B)
        for mode in modes:
            mk = mode_key(mode)
            base = mode.split("@")[0]
            for solver in SOLVERS:
                for sseed in SOLVER_SEEDS:
                    key = "%s|%s|%s|s%d" % (name, mk, solver, sseed)
                    if key in done:
                        continue
                    logline("START %s" % key)
                    t0 = time.time()
                    try:
                        if base == "perm":
                            res = QAP_SOLVER_FN[solver](m, budget, sseed, ctx)
                        else:
                            res = SOLVER_FN[solver](m, budget, sseed)
                        x = np.asarray(res["best_x"], dtype=np.int8)
                        feas = bool((feasible_rows(x, n) == 1).all())
                        E = float(m.energy(x))          # HUBO 真能量
                        obj = None
                        e_ok = True
                        if feas:
                            obj = qap_obj(A, B, perm_of_x(x, n))
                            e_ok = abs(E - obj) <= 1e-6 * max(abs(obj), 1.0)
                        row = dict(key=key, name=name, mode=mk, n=n,
                                   solver=solver, seed=sseed, opt=opt, E=E,
                                   E_solver=float(res["best_E"]),
                                   feas=feas, obj=obj, e_ok=e_ok,
                                   gapE=(E - opt) / opt * 100,
                                   gap=((obj - opt) / opt * 100
                                        if obj is not None else None),
                                   terms=hb["stats"]["n_terms"],
                                   nvars=hb["n_total"], lam=hb["lam"],
                                   t=round(time.time() - t0, 1),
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
                        logline("END %s E=%.8g 可行=%s obj=%s gapE=%+.3f%% "
                                "E口径=%s 重启=%d 翻转=%d t=%.0fs"
                                % (key, row["E"], row["feas"],
                                   ("%.6g" % row["obj"])
                                   if row["obj"] is not None else "-",
                                   row["gapE"],
                                   "OK" if row["e_ok"] else "不一致",
                                   row["n_restart"], row["n_flip"], row["t"]))
                    logline("PROGRESS %d 任务完成 | 累计 %.1fh"
                            % (len(done), (time.time() - t_all) / 3600))
    logline("==== QAP 全部结束：完成 %d，用时 %.2f 天 ===="
            % (len(done), (time.time() - t_all) / 86400))


if __name__ == "__main__":
    main()
