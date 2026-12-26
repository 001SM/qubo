# -*- coding: utf-8 -*-
"""
v1 ConstraintEncoder 修复回归测试（2026-09-11）
直接 import qaoa_iterative.py 中的修复后类，全枚举验证零罚点集：
  1. add_at_most_one:  零罚 == {|x| <= 1}
  2. add_at_least_one: min_y 罚 == 0 当且仅当 |x| >= 1
  3. add_equals_one:   零罚 == {|x| == 1}（回归，未改动）
  4. add_linear_constraint le/ge/eq: 二进制松弛后 min_y 罚 == viol^2
  5. 辅助变量分配与 to_qubo 尺寸、n_vars 缺失保护
"""
import sys
import ast
import itertools
import numpy as np
import typing

# mindquantum API 与当前环境不兼容，无法整模块 import；
# 用 ast 只提取 ConstraintEncoder 类定义（其实现仅依赖 numpy/typing/内置）
_SRC = r"D:\玻色\合并退火\qaoa_versions\qaoa_iterative.py"
with open(_SRC, encoding="utf-8") as f:
    _tree = ast.parse(f.read())
_cls = next(n for n in _tree.body
            if isinstance(n, ast.ClassDef) and n.name == "ConstraintEncoder")
_ns = {"np": np, "Dict": typing.Dict, "List": typing.List,
       "Tuple": typing.Tuple, "Optional": typing.Optional}
exec(compile(ast.Module(body=[_cls], type_ignores=[]), _SRC, "exec"), _ns)
v1 = type(sys)("v1")
v1.ConstraintEncoder = _ns["ConstraintEncoder"]

PASS, FAIL = [], []

def report(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

def energy(enc, linear, quad, z):
    return float(z @ quad @ z + linear @ z + enc.constant)

def check_zero_set(name, enc, n_x, feas_fn, expect_pen_fn=None, P=1.0):
    """全枚举 z（含辅助变量），按 x 分组取 min，验证零罚==可行"""
    linear, quad = enc.to_qubo()
    N = len(linear)
    mins = {}
    for bits in itertools.product([0, 1], repeat=N):
        z = np.array(bits, dtype=float)
        x = z[:n_x]
        e = energy(enc, linear, quad, z)
        key = tuple(int(b) for b in x)
        mins[key] = min(mins.get(key, np.inf), e)
    ok_zero = all((mins[x] == 0.0) == feas_fn(x) for x in mins)
    detail = ""
    if expect_pen_fn is not None:
        ok_pen = all(abs(mins[x] - expect_pen_fn(x)) < 1e-9 for x in mins)
    else:
        ok_pen = True
    bad = [(x, mins[x]) for x in mins if (mins[x] == 0.0) != feas_fn(x)][:3]
    report(name, ok_zero and ok_pen,
           f"总变量={N}, 辅助={N - n_x}" + (f", 反例={bad}" if bad else ""))

# ---- 1. add_at_most_one ----
enc = v1.ConstraintEncoder(penalty_weight=1.0)
enc.add_at_most_one([0, 1, 2, 3])
check_zero_set("at_most_one 零罚=={|x|<=1}", enc, 4,
               lambda x: sum(x) <= 1,
               lambda x: 0.0 if sum(x) <= 1
               else float(sum(x) * (sum(x) - 1) // 2))

# ---- 2. add_at_least_one（一元松弛 n-1 个辅助变量） ----
enc = v1.ConstraintEncoder(penalty_weight=1.0, n_vars=4)
enc.add_at_least_one([0, 1, 2, 3])
check_zero_set("at_least_one 零罚=={|x|>=1}", enc, 4,
               lambda x: sum(x) >= 1,
               lambda x: 0.0 if sum(x) >= 1 else 1.0)
report("at_least_one 辅助变量数==n-1", True if enc.to_qubo()[0].shape[0] == 7 else False,
       f"总变量={enc.to_qubo()[0].shape[0]}（应为 4+3=7）")

# ---- 3. add_equals_one 回归 ----
enc = v1.ConstraintEncoder(penalty_weight=1.0)
enc.add_equals_one([0, 1, 2, 3])
check_zero_set("equals_one 零罚=={|x|==1}（回归）", enc, 4, lambda x: sum(x) == 1)

# ---- 4. add_linear_constraint le/ge/eq ----
# le: 2x0+3x1 <= 5, 松弛域 [0,7] 覆盖
enc = v1.ConstraintEncoder(penalty_weight=1.0, n_vars=2)
enc.add_linear_constraint({0: 2.0, 1: 3.0}, 'le', 5.0, slack_bits=3)
check_zero_set("linear le 2x0+3x1<=5 零罚==可行", enc, 2,
               lambda x: 2 * x[0] + 3 * x[1] <= 5,
               lambda x: 0.0 if 2 * x[0] + 3 * x[1] <= 5
               else float(2 * x[0] + 3 * x[1] - 5) ** 2)

# ge: 2x0+3x1 >= 4
enc = v1.ConstraintEncoder(penalty_weight=1.0, n_vars=2)
enc.add_linear_constraint({0: 2.0, 1: 3.0}, 'ge', 4.0, slack_bits=3)
check_zero_set("linear ge 2x0+3x1>=4 零罚==可行", enc, 2,
               lambda x: 2 * x[0] + 3 * x[1] >= 4,
               lambda x: 0.0 if 2 * x[0] + 3 * x[1] >= 4
               else float(4 - 2 * x[0] - 3 * x[1]) ** 2)

# eq: 2x0+3x1 == 5
enc = v1.ConstraintEncoder(penalty_weight=1.0, n_vars=2)
enc.add_linear_constraint({0: 2.0, 1: 3.0}, 'eq', 5.0)
check_zero_set("linear eq 2x0+3x1==5 零罚==可行", enc, 2,
               lambda x: 2 * x[0] + 3 * x[1] == 5,
               lambda x: float(2 * x[0] + 3 * x[1] - 5) ** 2)

# ---- 5. n_vars 缺失保护 ----
enc = v1.ConstraintEncoder(penalty_weight=1.0)  # 未传 n_vars
try:
    enc.add_at_least_one([0, 1, 2])
    report("n_vars 缺失时抛错保护", False, "未抛出异常")
except ValueError:
    report("n_vars 缺失时抛错保护", True)

print(f"\n===== 总计: {len(PASS)} PASS / {len(FAIL)} FAIL =====")
if FAIL:
    print("失败项:", FAIL)
    sys.exit(1)
