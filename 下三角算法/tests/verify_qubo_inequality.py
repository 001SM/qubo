# -*- coding: utf-8 -*-
"""
验证"超立方体下三角法"（一元松弛）QUBO 不等式约束编码的精确性
文档: D:\\玻色\\下三角算法\\docs\\qubo_inequality_encoding.md
验证项:
  1. QUBO 矩阵展开 == 直接平方表达式（矩阵系数正确性）
  2. <= 编码精确性: min_y P = 0 当且仅当 sum(x) <= C
  3. >= 编码精确性: min_y P = 0 当且仅当 sum(x) >= C
  4. 加权推广 w·x <= C（整数权重）
  5. m = C-1 维松弛的失效点演示（差一问题）
  6. 最小正罚项（能隙）= 1
  7. v1 代码 add_at_most_one / add_at_least_one 系数的精确性检验
"""
import itertools

# ── 基础罚项 ──────────────────────────────────────────────
def P_le(x, y, C, w=None):
    wx = sum(wi*xi for wi, xi in zip(w, x)) if w else sum(x)
    s = wx + sum(y) - C
    return s * s

def P_ge(x, y, C):
    s = sum(x) - sum(y) - C
    return s * s

# ── QUBO 构建（下三角法）─────────────────────────────────
def build_le(n, m, C, w=None):
    """(sum w_i x_i + sum y_j - C)^2 的 QUBO; w=None 时全1"""
    N = n + m
    w = w or [1]*n
    c = list(w) + [1]*m          # 系数向量（常数项单独处理）
    linear = [ci*ci - 2*C*ci for ci in c]
    quad = {}
    for i in range(N):
        for j in range(i+1, N):
            quad[(i, j)] = 2*c[i]*c[j]
    return linear, quad, C*C

def build_ge(n, m, C):
    """(sum x_i - sum y_j - C)^2 的 QUBO"""
    N = n + m
    c = [1]*n + [-1]*m
    linear = [ci*ci - 2*C*ci for ci in c]
    quad = {}
    for i in range(N):
        for j in range(i+1, N):
            quad[(i, j)] = 2*c[i]*c[j]
    return linear, quad, C*C

def eval_qubo(z, linear, quad, const):
    v = sum(linear[i]*z[i] for i in range(len(z)))
    for (i, j), cf in quad.items():
        v += cf * z[i] * z[j]
    return v + const

def bits(k, n):
    return [(k >> i) & 1 for i in range(n)]

# ═════════════════════════════════════════════════════════
def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail and not cond else ""))
    return cond

print("=" * 62)
print("检验 1: QUBO 矩阵展开 == 平方表达式（无加权 + 加权 + >= 方向）")
ok = True
for n, m, C, w in [(4, 3, 3, None), (5, 4, 6, [2, 3, 1, 5, 4]), (4, 3, 2, None)]:
    linear, quad, const = build_le(n, m, C, w)
    for kx in range(2**n):
        for ky in range(2**m):
            z = bits(kx, n) + bits(ky, m)
            if abs(eval_qubo(z, linear, quad, const) - P_le(z[:n], z[n:], C, w)) > 1e-9:
                ok = False
n, m, C = 5, 3, 2
linear, quad, const = build_ge(n, m, C)
for kx in range(2**n):
    for ky in range(2**m):
        z = bits(kx, n) + bits(ky, m)
        if abs(eval_qubo(z, linear, quad, const) - P_ge(z[:n], z[n:], C)) > 1e-9:
            ok = False
check("矩阵系数与平方逐点一致（全空间穷举）", ok)

print("检验 2: <= 编码精确性（n=5, C=3, m=C=3, 全 32 个 x）")
n, C, m = 5, 3, 3
ok, gap_ok = True, True
min_pos = None
for kx in range(2**n):
    x = bits(kx, n)
    best = min(P_le(x, bits(ky, m), C) for ky in range(2**m))
    if sum(x) <= C:
        if best != 0: ok = False
    else:
        if best != (sum(x) - C)**2: ok = False
        if min_pos is None or best < min_pos: min_pos = best
check("零罚项集合 == 可行集", ok)
check("不可行时最小罚项 == (sum-C)^2", ok)
check(f"最小正罚项（单违反能隙）= 1", min_pos == 1, f"实际={min_pos}")

print("检验 3: >= 编码精确性（n=5, C=2, m=n-C=3, 全 32 个 x）")
n, C, m = 5, 2, 3
ok = True
min_pos = None
for kx in range(2**n):
    x = bits(kx, n)
    best = min(P_ge(x, bits(ky, m), C) for ky in range(2**m))
    if sum(x) >= C:
        if best != 0: ok = False
    else:
        if best != (C - sum(x))**2: ok = False
        if min_pos is None or best < min_pos: min_pos = best
check("零罚项集合 == 可行集", ok)
check(f"最小正罚项 = 1", min_pos == 1, f"实际={min_pos}")

print("检验 4: 加权推广 w·x <= C（w=[2,3,5,1,4], C=6, m=C=6）")
n, C, m = 5, 6, 6
w = [2, 3, 5, 1, 4]
ok = True
for kx in range(2**n):
    x = bits(kx, n)
    wx = sum(wi*xi for wi, xi in zip(w, x))
    best = min(P_le(x, bits(ky, m), C, w) for ky in range(2**m))
    if wx <= C:
        if best != 0: ok = False
    else:
        if best != (wx - C)**2: ok = False
check("加权情形零罚项集合 == 可行集", ok)

print("检验 5: m = C-1 维松弛的失效点（n=3, C=2, m=1）")
n, C, m = 3, 2, 1
flaw = []
for kx in range(2**n):
    x = bits(kx, n)
    best = min(P_le(x, bits(ky, m), C) for ky in range(2**m))
    if sum(x) <= C and best != 0:
        flaw.append((x, best))
check("m=C-1 时全零点是唯一误差点", len(flaw) == 1 and flaw[0][0] == [0,0,0] and flaw[0][1] == 1,
      f"误差点={flaw}")

print("检验 6: 取补等价性（>= 视角A == 视角B 逐点一致）")
n, C, m = 4, 2, 2  # 视角B中 y 维数 = n-C = 2
ok = True
for kx in range(2**n):
    for ky in range(2**m):
        x, y = bits(kx, n), bits(ky, m)
        # 视角A: (sum x - sum y - C)^2
        a = (sum(x) - sum(y) - C)**2
        # 视角B: <= 构造作用于 z=1-x, 右端 n-C: (sum z + sum y - (n-C))^2
        z = [1-v for v in x]
        b = (sum(z) + sum(y) - (n - C))**2
        if a != b: ok = False
check("两种视角罚项完全相同", ok)

print("检验 7: v1 代码 at_most_one / at_least_one 系数的精确性")
def v1_at_most_one(x, P=1.0):
    # v1: 每对 (a,b): -P*xa - P*xb + 2P*xa*xb
    n = len(x)
    v = 0.0
    for a in range(n):
        for b in range(a+1, n):
            v += -P*x[a] - P*x[b] + 2*P*x[a]*x[b]
    return v

def correct_at_most_one(x, P=1.0):
    # 精确版: 纯下三角 P * sum_{a<b} xa*xb  (0 当且仅当 <=1)
    n = len(x)
    return P * sum(x[a]*x[b] for a in range(n) for b in range(a+1, n))

n = 3
v1_vals = {k: v1_at_most_one(bits(k, n)) for k in range(2**n)}
feas = {k: sum(bits(k, n)) <= 1 for k in range(2**n)}
# 精确要求: 可行点罚 0, 不可行点罚 > 0, 且 max(可行) < min(不可行)
v1_ok = all((v1_vals[k] == 0) == feas[k] for k in range(2**n))
corr_ok = True
for k in range(2**n):
    v = correct_at_most_one(bits(k, n))
    if (v == 0) != feas[k]: corr_ok = False
check("正确版 T(x): 零点集==可行集", corr_ok)
check("v1 系数版: 零点集==可行集", v1_ok,
      f"v1值表={ {k: v for k, v in v1_vals.items()} }")

def v1_at_least_one(x, P=1.0):
    # v1: 每对 (a,b): -P*xa - P*xb + P*xa*xb
    n = len(x)
    v = 0.0
    for a in range(n):
        for b in range(a+1, n):
            v += -P*x[a] - P*x[b] + P*x[a]*x[b]
    return v

v1_vals2 = {k: v1_at_least_one(bits(k, n)) for k in range(2**n)}
feas2 = {k: sum(bits(k, n)) >= 1 for k in range(2**n)}
v1_ok2 = all((v1_vals2[k] == 0) == feas2[k] for k in range(2**n))
# 松弛版精确编码: (sum x - sum y - 1)^2, y in {0,1}^{n-1}
def exact_at_least_one(x):
    n = len(x)
    return min((sum(x) - sum(bits(ky, n-1)) - 1)**2 for ky in range(2**(n-1)))
relax_ok = all((exact_at_least_one(bits(k, n)) == 0) == feas2[k] for k in range(2**n))
check("松弛版 (sum x - sum y - 1)^2: 零点集==可行集", relax_ok)
check("v1 系数版 at_least_one: 零点集==可行集", v1_ok2,
      f"v1值表={v1_vals2}")

print("=" * 62)
print("总结: 全部通过 = 编码数学上精确可行")
