# 下三角算法 —— 一元松弛 + 下三角装配编码

**一句话**：把带**不等式约束**的组合优化问题编码成 QUBO / HUBO ——
用一元松弛（unary slack）引入松弛量，靠 `min_y` **闭式消元**把松弛块解析消掉，
再用**严格下三角装配**写出不重复计项的 QUBO 矩阵；**不做二次项化**，省掉 Rosenberg 式
约 40 万辅助变量。同一套「strict 优先 + 兜底」哲学用在 MIPLIB 与 QAP 两个题库上。

**根目录**：`D:\玻色\下三角算法`（模块根记忆：`D:\玻色\MEMORY.md`；本目录：`MEMORY.md`）

---

## 一、目录结构

```
D:\玻色\下三角算法\
├─ docs\                  ★ 编码理论
│   ├─ algorithm_pseudocode.md         七层伪代码：编码→预处理→初值→可行化→优化→精修→独立校验
│   ├─ encoding_unary_binary_triangle.md   一元/二进制松弛 + 下三角装配
│   ├─ qubo_inequality_encoding.md         不等式约束 → QUBO 罚项
│   ├─ related_work_unary_slack.md         一元松弛相关工作
│   ├─ related_work_simplex_encoding.md    simplex 编码相关工作
│   ├─ simplex_vs_slack_report.md          simplex vs slack 对比报告
│   ├─ papers\                             论文：一种编码量子优化算法组合问题不等式约束的新方法.pdf
│   ├─ screenshots\                        早期推导截图（2024-12 ~ 2025-01）
│   └─ 报错.txt                            早期 sympy 展开报错原始转储
├─ tests\
│   ├─ miplib_hard\   ★ 核心实现
│   │   ├─ miplib_sa_test.py   一元松弛编码 + 多周期回热 SA + LNS 内核（被其它脚本 `as core` 复用）
│   │   ├─ miplib_parallel.py  并行调度（--jobs）
│   │   ├─ verify_sol.py       独立校验（还原原始变量空间 → 独立解析器复算 → 违行=0 才报告）
│   │   ├─ lns_improve.py      LNS 破坏-重建精修
│   │   └─ dump_and_verify.py  MPS 解析与逐行核对
│   ├─ miplib_qubo\   QUBO/HUBO 构建与经典求解器对拍
│   │   ├─ qubo_build.py / hubo_build.py / hybrid_build.py / simplex_build.py   四种编码构建
│   │   ├─ hubo_classic.py     ★ greedy / sa / tabu / ils 对比（HUBO 不经二次化直接评能量）
│   │   ├─ hubo_bench.py / hubo_pilot.py / hubo_solver.py / run_{qubo,hybrid,warm}_sa.py
│   │   ├─ verify_hubo.py / verify_simplex(_small).py / verify_hybrid_small.py / verify_center.py
│   │   ├─ cbc_worker.py / classic_report.py / compare_all.py / analyze_skip_cause.py
│   │   ├─ check_coef_integrality.py / gcd_test.py / diag_scale.py / term_dist.py / probe_rows.py
│   │   └─ HUBO验证与效率对比.md / qubo_results.md / classic_results.md / hybrid_results.md /
│   │       warm_results.md / compare_all.md / hubo_bench.md / 实验数据分析.md
│   ├─ miplib_easy | miplib_int | miplib_val | miplib_probe | miplib_probe2 |
│   │  miplib_beat | miplib_run2 | miplib_run3 | miplib_run4     实例分片 + best_*.npy + 日志
│   └─ qaplib\       ★ QAP 线（同一套编码哲学）
│       ├─ qap_hubo.py         QAPLIB → HUBO（不二次化，直接任意阶项表；one-hot 用 strict+兜底）
│       ├─ qap_bench.py / qap_solvers.py / qap_report.py / qap_difficulty.py
│       ├─ qap_fetch_wide.py   从 QAPLIB 站抓实例（.dat/.sln）
│       ├─ verify_qap_solvers.py
│       └─ *.dat / *.sln       17 个认证最优实例 + legacy\ 运行日志
├─ experiments\ws-20260913\   λ 标定期脚本：qap_lambda_scan / qap_all17_check / qap_diag /
│                             qap_hubomodel_check / qap_fix_test / qap_init_test / qap_row_inspect /
│                             qap_sum / miplib_split_plan / seed_miplib_slices ＋ *.out 快照
└─ data\                      MIPLIB 原始数据：cod105.mps / neos-4954274-beardy.mps(.sol) / ttt.sol /
                              SCIPOptSuite-9.2.0-win64.exe
```

**外部数据**：`D:\miplib_ascii`（MIPLIB `.mps` 集合，因 CBC 读不了非 ASCII 路径而单独放置）。

**两个短路径入口（junction / 符号链接）**

| 路径 | 指向 | 用途 |
|---|---|---|
| `D:\qap_run`  | `D:\玻色\下三角算法\tests\qaplib`       | QAP 基准入口 |
| `D:\hubo_run` | `D:\玻色\下三角算法\tests\miplib_qubo`  | MIPLIB→HUBO 基准入口 |

> ⚠ 这两个链接在本目录被重命名/搬迁时会失效，需同步重建。

## 二、编码核心（本线的全部价值所在）

```
输入约束：lb_r ≤ Σ_j a_rj·x_j ≤ ub_r            (x ∈ {0,1}^n)

① 一元松弛：引入 y 块（s ∈ [0,C] 用 s 个二进变量表示）
   le: P·(Σa x + Σy − C)²      ge: P·(Σa x − Σy − C)²
② min_y 闭式消元（一元松弛独有，二进制松弛做不到）
   min_y (Σa x ± |y| − C)² = max(0, viol)²
   ⇒ y 块被解析消去，罚项直接写成违约量平方
③ 下三角装配（需要显式 QUBO 矩阵时）
   Q_kk = w·(a_k² + 2·const·a_k)        ← 对角（利用 z²=z）
   Q_kl = w·2·a_k·a_l  (k < l)          ← 严格下三角，不重复计
```

**两个定标（错了会让搜索冻结或失稳）**
- 行归一化 `s_r = max(max_j|a_rj|, |lb_r|, |ub_r|, 1)`，控制谱宽 O(C²)；
- 逐行罚权只需 > Δmax_obj / viol_unit²，**过大反而冻结搜索**。

**QAP 侧 λ 规则**（与 MIPLIB 不同，踩过坑）：
`λ = max_{i,j}(Σ_k|A_ik| · Σ_l|B_jl|)`。用 MIPLIB 的 `2·cmax` 会少一个 n 因子，
正是首轮 **12/17 实例 HUBO 全局最优落在不可行点** 的原因。

## 三、怎么跑

```bash
# MIPLIB 主流程（结果写 tests\miplib_xxx\results.md，独立校验报告另出）
python "D:\玻色\下三角算法\tests\miplib_hard\miplib_sa_test.py" --dir <实例目录>
python "D:\玻色\下三角算法\tests\miplib_hard\miplib_parallel.py" --dir <实例目录> --jobs 6

# HUBO 经典求解器对比
python "D:\玻色\下三角算法\tests\miplib_qubo\hubo_classic.py"

# QAP 基准（也可走 D:\qap_run）
python "D:\玻色\下三角算法\tests\qaplib\qap_bench.py"
```

所有脚本内部自带 `sys.path.insert(0, r"D:\玻色\下三角算法\tests\...")`，**不依赖 cwd**。

## 四、与另一条线的关系

`合并退火` 是本课题的另一条路线。本目录里 `tests\miplib_qubo\run_{qubo,hybrid,warm}_sa.py`
会引入 `D:\玻色\合并退火\{qaoa_versions, sa_versions}` 作为子问题求解器 ——
**那条线改名或搬家会影响这几个脚本**（当前路径已同步修正）。
