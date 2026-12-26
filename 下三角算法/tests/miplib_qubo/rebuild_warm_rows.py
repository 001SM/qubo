# -*- coding: utf-8 -*-
"""从 warm_run.log 重建 warm_rows.json（供 run_warm_sa.py 增量报告续用）。

用途：实验中途进程被原生层崩溃带走、报告未落盘时，把日志里已完成的结果
还原成结构化行，使后续只补跑缺失实例也能输出完整对比表。
用法：python rebuild_warm_rows.py [log] [out.json]
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

RE_HEAD = re.compile(r"===== (\S+) =====")
RE_PARSE = re.compile(r"解析 [\d.]+s\s+变量 (\d+)\s+行 (\d+)\s+\w+\s+纸面最优 (\S+)")
RE_LP = re.compile(r"LP\(HiGHS\) [\d.]+s\s+界=(\S+)\s+选取 (\S+)")
RE_CBC = re.compile(r"CBC\(\d+s\) 实际 \d+s\s+status=(.*?)\s+解目标=(\S+)\s+违反行=")
RE_SOL = re.compile(r"官方已知解 (?:有|无)\s+解目标=(\S+)")
RE_ENC = re.compile(r"编码 ([\d.]+)s\s+strict=(\d+) 兜底=(\d+) 跳过=(\d+)\s+"
                    r"松弛=(\d+) 辅助=(\d+)\s+QUBO=(\d+) 耦合=(\d+)")
RE_X0 = re.compile(r"\[([\w-]+)\] 热启动向量：QUBO能量=(\S+)\s+"
                   r"自由变量压缩(\d+)次\s+原空间目标=(\S+)\s+违反行=(\d+)/\d+")
RE_RES = re.compile(r"\[(cold|warm-[\w]+)\] QUBO能量=(\S+?)\(\+?const (\S+?)\)\s+"
                    r"原空间目标=(\S+)\s+纸面=(\S+)\s+gap=(\S+)%\s+LPgap=(\S+)%\s+"
                    r"违反=(\d+)/(\d+)\s+翻转=(\S+)\s+轮数=(\d+)\s+耗时=(\d+)s")


def num(s):
    if s in ("-", "None", ""):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def main():
    log = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "warm_run.log")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "warm_rows.json")
    ctx = {}
    rows = []
    with io.open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RE_HEAD.search(line)
            if m:
                ctx = {"name": m.group(1), "x0": {}}
                continue
            if "name" not in ctx:
                continue
            if (m := RE_PARSE.search(line)):
                ctx["n"], ctx["m"], ctx["paper"] = int(m.group(1)), int(m.group(2)), num(m.group(3))
            elif (m := RE_LP.search(line)):
                ctx["lp"] = num(m.group(1))
            elif (m := RE_CBC.search(line)):
                ctx["cbc"] = num(m.group(2))
            elif (m := RE_SOL.search(line)):
                ctx["sol"] = num(m.group(1))
            elif (m := RE_ENC.search(line)):
                (ctx["build"], _st, _fb, _sk, ctx["n_slack"], ctx["n_aux"],
                 ctx["n_total"], ctx["nnz"]) = (
                    float(m.group(1)), int(m.group(2)), int(m.group(3)),
                    int(m.group(4)), int(m.group(5)), int(m.group(6)),
                    int(m.group(7)), int(m.group(8)))
            elif (m := RE_X0.search(line)) and m.group(1) != "cold":
                ctx["x0"][m.group(1)] = (num(m.group(2)), num(m.group(4)),
                                         int(m.group(5)))
            elif (m := RE_RES.search(line)):
                src = m.group(1)
                key = src[5:] if src.startswith("warm-") else None
                xe = ctx["x0"].get(key, (None, None, None)) if key else (None, None, None)
                rows.append(dict(
                    name=ctx["name"], src=src, n=ctx.get("n"), m=ctx.get("m"),
                    lp=ctx.get("lp"), cbc=ctx.get("cbc"), sol=ctx.get("sol"),
                    x0_obj=xe[0], x0_bad=xe[2], x0_e=xe[1],
                    energy=num(m.group(2)), obj=num(m.group(4)),
                    paper=ctx.get("paper"), gap=num(m.group(6)),
                    lpgap=num(m.group(7)), nbad=int(m.group(8)),
                    flips=None if m.group(10) == "-" else int(m.group(10)),
                    rnd=int(m.group(11)), wall=int(m.group(12)),
                    build=ctx.get("build"), n_total=ctx.get("n_total"),
                    nnz=ctx.get("nnz"), n_slack=ctx.get("n_slack"),
                    n_aux=ctx.get("n_aux")))
    # 同一 (实例, 来源) 只保留最后一条（支持日志里有重复运行）
    merged = {}
    for r in rows:
        merged[(r["name"], r["src"])] = r
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=1)
    print("重建 %d 行 -> %s" % (len(merged), out))
    for k in merged:
        print("  ", k)


if __name__ == "__main__":
    main()
