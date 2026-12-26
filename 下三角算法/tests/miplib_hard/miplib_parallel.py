# -*- coding: utf-8 -*-
"""
MIPLIB × 一元松弛编码 SA —— 并行调度器
=====================================

用法示例：
  python miplib_parallel.py --dir D:\玻色\下三角算法\tests\miplib_easy --jobs 6 \
      --cbc 300 --budget 900 --instances mod010,cap6000,qap10

设计：
  任务池 = [CBC 基线(每实例1个)] + [SA 副本(每实例 R 个, R = max(1, jobs//实例数))]
  父进程负责：任务调度、进度汇总(progress.json)、结果汇总(results.md)、
             对最优解做独立可行性校验（可靠性把关）
  子进程负责：解析实例、CBC/SA 求解、逐副本日志（replica_<inst>_<r>.log）

留 2 个逻辑核给系统与交互，其余给算法。
"""

import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime

if sys.platform == "win32":       # 控制台 GBK 会因符号字符中断实验，统一 UTF-8
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace")

import numpy as np

CORE_DIR = os.path.dirname(os.path.abspath(__file__))


# ────────────────────────── 子进程任务 ──────────────────────────
def _boot():
    sys.path.insert(0, CORE_DIR)
    import miplib_sa_test as core
    return core


def task_cbc(payload):
    name, cbc_sec = payload
    core = _boot()
    t0 = time.time()
    inst = core.Instance(name, os.path.join(core.DIR, name + ".mps"))
    st, obj, sol = core.cbc_baseline(name, cbc_sec)
    x = core.cbc_sol_to_x(inst, sol)
    if x is not None:
        np.save(os.path.join(core.DIR, "cbc_%s.npy" % name), x)
    return dict(kind="cbc", name=name, status=st, obj=obj,
                has_sol=x is not None, wall=round(time.time() - t0))


def task_sa(payload):
    name, rep, budget, seed, init_path, perturb, rnd = payload
    core = _boot()
    core.LOG_PATH = os.path.join(core.DIR, "replica_%s_%d.log" % (name, rep))
    core.PROG_PATH = os.path.join(core.DIR, "progress_%s_%d.json" % (name, rep))
    inst = core.Instance(name, os.path.join(core.DIR, name + ".mps"))
    lp_val, x_lp = inst.lp_relax()
    cbc_path = os.path.join(core.DIR, "cbc_%s.npy" % name)
    x_cbc = np.load(cbc_path) if os.path.exists(cbc_path) else None
    sol_obj, x_known = core.load_known_sol(inst)
    if not core.USE_SOL_INIT:
        x_known = None
    # 精英共享：后续轮次以全局最优为起点（副本 0 原样，其余按比例扰动）
    if init_path and os.path.exists(init_path):
        x0 = np.load(init_path)
        if perturb > 0 and x0.size == inst.n:
            r = np.random.default_rng(seed + 7717)
            k = max(1, int(perturb * inst.n))
            x0 = x0.copy()
            x0[r.choice(inst.n, size=k, replace=False)] ^= 1
        if x0.size == inst.n:
            x_known = x0

    def prog(nm, phase, flips, elapsed, best, viol, lam, T):
        with open(core.PROG_PATH, "w", encoding="utf-8") as f:
            json.dump(dict(replica=rep, instance=nm, phase=phase,
                           flips=int(flips), elapsed_s=round(elapsed, 1),
                           best_feasible_obj=best, total_viol=round(viol, 6),
                           lam=lam, T=T, updated=datetime.now().isoformat()),
                      f, ensure_ascii=False)

    t0 = time.time()
    res = core.sa_solve(inst, budget, seed=seed, prog=prog, x_init=x_lp,
                        x_warm=x_cbc, x_known=x_known)
    val = None
    if res["feasible"]:
        val = float(res["obj"])
        if not inst.minimize:
            val = -val
        val = val + inst.obj_const
    return dict(kind="sa", name=name, rep=rep, seed=seed, round=rnd,
                feasible=res["feasible"], val=val, flips=res["flips"],
                repair_ok=res["repair_ok"], wall=round(time.time() - t0),
                x=res["x"] if res["feasible"] else None,
                lp=lp_val, sol_obj=sol_obj)


# ────────────────────────── 父进程：汇总与校验 ──────────────────────────
def verify(core, name, x, obj_const, minimize):
    """独立复算：把解代回原约束，返回 (违反行数, 总违约, 目标值)"""
    inst = core.Instance(name, os.path.join(core.DIR, name + ".mps"))
    lhs = inst.lhs_init(x)
    v = inst.viol(lhs)
    nbad = int((v > inst.tol).sum())
    val = float(inst.c @ x)
    if not minimize:
        val = -val
    val = val + obj_const
    return nbad, float(v.sum()), val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--cbc", type=int, default=300)
    ap.add_argument("--budget", type=int, default=900)
    ap.add_argument("--seed", type=int, default=20260912)
    ap.add_argument("--use-sol", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--perturb", type=float, default=0.01)
    ap.add_argument("--preset", default="none",
                    choices=["none", "validate", "beat"])
    args = ap.parse_args()

    # 两条线预设：validate=准确性验证（快、多实例、对比已证明最优）
    #            beat=超越纸面值（猛、少实例、多轮精英共享）
    if args.preset == "validate":
        args.cbc, args.budget, args.rounds, args.perturb = 120, 600, 1, 0.0
    elif args.preset == "beat":
        args.cbc, args.budget, args.rounds, args.perturb = 300, 1200, 3, 0.02

    os.environ["MIPLIB_DIR"] = args.dir
    os.environ["MIPLIB_CBC_SECONDS"] = str(args.cbc)
    os.environ["MIPLIB_USE_SOL"] = str(args.use_sol)
    names = [n.strip() for n in args.instances.split(",") if n.strip()]

    core = _boot()
    log = core.log
    solu = core.load_solu()
    log(f"===== 并行实验启动 jobs={args.jobs} cbc={args.cbc}s "
        f"sa_budget={args.budget}s/副本 instances={names} =====")
    for n in names:
        if n in solu:
            log(f"  参考值 {n}: {solu[n][0]} {solu[n][1]}"
                f"{'（未证明最优，可尝试超越）' if solu[n][0] == '=best=' else '（已证明最优）'}")

    R = max(1, args.jobs // max(1, len(names)))
    total_tasks = len(names) + args.rounds * len(names) * R
    log(f"任务池：CBC {len(names)} 个 + SA {args.rounds} 轮 × {len(names)}×{R} 副本 "
        f"= {total_tasks - len(names)} 个（每副本 {args.budget}s）")

    results, cbc_info = [], {}
    best = {n: None for n in names}
    t_start = time.time()
    done = 0
    ctx = mp.get_context("spawn")

    def handle(r):
        nonlocal done
        done += 1
        if r["kind"] == "cbc":
            cbc_info[r["name"]] = r
            log(f"  [CBC] {r['name']}: status={r['status']} obj={r['obj']} "
                f"解={'有' if r['has_sol'] else '无'} wall={r['wall']}s")
        else:
            tag = "可行" if r["feasible"] else "不可行"
            log(f"  [SA ] {r['name']} r{r['round']} 副本{r['rep']} ({r['seed']}): "
                f"{tag} val={r['val']} flips={r['flips']/1e6:.1f}M wall={r['wall']}s")
            if r["feasible"]:
                cur = best[r["name"]]
                if cur is None or r["val"] < cur["val"]:
                    best[r["name"]] = r
                    # 原子写：子进程可能正在 np.load 同一文件，先写临时再 replace，避免读坏
                    bp = os.path.join(core.DIR, "best_%s.npy" % r["name"])
                    tmp = bp + ".tmp%d" % os.getpid()
                    np.save(tmp, r["x"])
                    os.replace(tmp, bp)
        with open(os.path.join(core.DIR, "progress.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "updated": datetime.now().isoformat(),
                "elapsed_s": round(time.time() - t_start),
                "tasks_done": done, "tasks_total": total_tasks,
                "per_instance": {n: (None if best[n] is None else best[n]["val"])
                                 for n in names},
            }, f, ensure_ascii=False, indent=1)

    with ctx.Pool(processes=args.jobs) as pool:
        for r in pool.imap_unordered(
                _dispatch, [("cbc", (n, args.cbc)) for n in names]):
            handle(r)
        for rnd in range(1, args.rounds + 1):
            tasks = []
            for i, n in enumerate(names):
                init = os.path.join(core.DIR, "best_%s.npy" % n)
                for rep in range(R):
                    pert = 0.0 if rep == 0 else args.perturb * rep
                    tasks.append(("sa", (n, rep, args.budget,
                                         args.seed + 1000 * i + 100 * rnd + rep,
                                         init, pert, rnd)))
            log(f"── 第 {rnd}/{args.rounds} 轮启动（{len(tasks)} 个副本，"
                f"精英共享={'开' if rnd > 1 else '首轮'}）")
            for r in pool.imap_unordered(_dispatch, tasks):
                handle(r)

    # 结果汇总 + 独立校验
    rows = []
    for n in names:
        b = best[n]
        inst = core.Instance(n, os.path.join(core.DIR, n + ".mps"))
        so, _xk = core.load_known_sol(inst)
        # 优先用权威 .solu 值（=opt= 已证明 / =best= 未证明）
        ref = solu.get(n)
        bk = ref[1] if ref else (so if so is not None else core.BEST_KNOWN.get(n))
        bk_tag = ref[0] if ref else "-"
        if b is None:
            rows.append(dict(name=n, n=inst.n, m=inst.m, nnz=inst.nnz,
                             lp=None, cbc=None, sol=bk, obj=None, gap=None,
                             flips=None))
            log(f"  [汇总] {n}: 无可行解（CBC status={cbc_info.get(n,{}).get('status')}）")
            continue
        nbad, viol, val = verify(core, n, b["x"], inst.obj_const, inst.minimize)
        gap = None if bk in (None, 0) else (val - bk) / abs(bk) * 100
        beat = (bk is not None) and (val < bk - 1e-9) and bk_tag == "=best="
        # 准确性判定：对 =opt= 实例，是否命中已知最优（相对误差 < 1e-6）
        hit = (bk is not None) and bk_tag == "=opt=" \
            and abs(val - bk) <= 1e-6 * max(1.0, abs(bk))
        rows.append(dict(name=n, n=inst.n, m=inst.m, nnz=inst.nnz,
                         lp=b.get("lp"), cbc=cbc_info.get(n, {}).get("obj"),
                         sol=bk, tag=bk_tag, obj=val, gap=gap, flips=b["flips"],
                         nbad=nbad, viol=viol, beat=beat, hit=hit))
        mark = ""
        if beat:
            mark = "  [超越纸面数据]"
        elif hit:
            mark = "  [命中已知最优]"
        log(f"  [汇总] {n}: SA最优={val:.8g} 纸面={bk}({bk_tag}) "
            f"gap={gap if gap is None else round(gap,3)}% "
            f"独立校验: 违反行数={nbad} 总违约={viol:.3g}" + mark)

    lines = ["# MIPLIB × 一元松弛编码 SA（并行版）结果", "",
             f"生成时间：{datetime.now().isoformat()}",
             f"每实例：CBC {args.cbc}s + SA {args.budget}s × {R} 副本（并行 {args.jobs} 进程）",
             f"官方解热启动：{'开' if args.use_sol else '关（仅校验）'}", "",
             "| 实例 | n | m | nnz | LP界 | CBC | SA最优 | 纸面最优 | 状态 | gap% | 违反行数 | 命中/超越 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def f6(v):
            return "-" if v is None else f"{v:.8g}"
        g = "-" if r.get("gap") is None else f"{r['gap']:.3f}"
        nb = "-" if r.get("nbad") is None else str(r["nbad"])
        lines.append(f"| {r['name']} | {r['n']} | {r['m']} | {r['nnz']} | "
                     f"{f6(r.get('lp'))} | {f6(r.get('cbc'))} | {f6(r.get('obj'))} | "
                     f"{f6(r.get('sol'))} | {r.get('tag','-')} | {g} | {nb} | "
                     f"{'超越' if r.get('beat') else ('命中最优' if r.get('hit') else '否')} |")
    with open(os.path.join(core.DIR, "results_parallel.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"===== 完成，结果写入 results_parallel.md（总耗时 "
        f"{(time.time()-t_start)/60:.1f} 分钟） =====")
    # ── 强制独立校验：导出原始变量空间 .sol 并用独立校验器判定 ──
    try:
        import subprocess
        r = subprocess.run([sys.executable,
                            os.path.join(CORE_DIR, "dump_and_verify.py"),
                            core.DIR, ",".join(names)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        for ln in (r.stdout or "").splitlines():
            log("  [校验] " + ln)
        log(f"  独立校验报告: {os.path.join(core.DIR, 'verification_report.md')}")
    except Exception as e:
        log(f"  [校验] 独立校验调用失败: {e}")


def _dispatch(task):
    kind, payload = task
    return task_cbc(payload) if kind == "cbc" else task_sa(payload)


if __name__ == "__main__":
    main()
