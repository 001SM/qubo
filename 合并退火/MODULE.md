# 合并退火 —— QAOA-in-QAOA 迭代消元 + 自研 SA 变体

**一句话**：把大组合优化问题随机切成 ≤K 个变量的小子图 → 各子图独立求解 → 多轮交叉投票 +
边权重传播 → 固定高置信度变量并消元 → 压缩图后循环。论文路线是 QAOA-in-QAOA，
本目录的实现用 **模拟退火（SA）** 当子问题求解器，V6 起换成论文的「随机分区 + **合并图**（Merge Graph）」机制。

**根目录**：`D:\玻色\合并退火`（模块根记忆：`D:\玻色\MEMORY.md`；本目录：`MEMORY.md`）

---

## 一、目录结构

```
D:\玻色\合并退火\
├─ qaoa_iterative_v3.py    ★ 基座：QuboGraph / QuboNode 双向链表、边权重传播、全局投票、自适应阈值
│                           （被 sa_versions 全部依赖，必须留在本目录根）
├─ gen_v6.py / write_v6.py / write_v6_v2.py    生成 sa_iterative_v6.py 的代码生成器
├─ read_pdf.py                                 抽 qaoa_in_qaoa.pdf 文本 → pdf_extract.txt
├─ pdf_extract.txt                             论文文本快照
├─ qaoa_versions\          QAOA 侧版本：qaoa_iterative.py(v1) / _v2 / _v5
├─ sa_versions\            ★ 自研 SA 变体
│   ├─ sa_iterative_v1.py     基础版（固定 20 轮投票，无 boost）
│   ├─ sa_iterative_v4.py     增强版（动态投票轮数 + 指数 boost_alpha=1.0）
│   ├─ sa_iterative_v5.py     保守版（置信度门槛 0.95）
│   ├─ sa_iterative_v6.py     ★ 随机分区 + 合并图（论文 QAOA2 机制）
│   └─ sa_iterative_v6mp.py   ★ V6 多进程并行版（ProcessPoolExecutor，跑满多核）
├─ experiments\            对比实验：compare_annealing / compare_large_scale / compare_large_v2 /
│                          compare_v3 / compare_v5_full / compare_v8(b) / compare_with_bnb /
│                          benchmark_sa / run_sa_benchmark / branch_and_bound / bnb_v2 /
│                          exp_v5_N100 / exp_v5_N5000 / exp_v6_N1000 / exp_v7_N1000 /
│                          experiment_large_ising / experiment_v5 / plot_* / analyze_dwave_time / search_1000
├─ tests\                  验证与规模实验：test_v4* / test_v5* / test_v6* / test_v4v5* / test_v4v6* /
│                          test_ising / test_random / test_nontrivial / test_30vars / test_sa_* /
│                          test_diversity / test_format_mismatch / cls_sa_parallel / quick_cls_sa /
│                          run_cls_n{100,1000,2000} / run_cls200 / run_n2000 / run_v6mp_n{100,1000,2000} /
│                          run_bnb_n100 / run_bnb_v2_n100 / debug_bnb_lb{,2,3} / compare_n100 /
│                          compare_n1000_v2 / verify_n100(_v2)  ＋ 同名 *.txt 运行日志与结果
├─ data\                   Ising 项目数据：A_obj1.npz / A_obj.npz / A_obj_old.npz /
│                          A_constraint_old.npz / A_constraint1.npz / A_constraint111.npz
└─ docs\                   PROJECT_MEMORY.md（算法心流+六大瓶颈） / CHAT_LOG.md（8 轮对话复盘） /
                           experiment_log.md（实验记录 06-14→06-25） / papers\qaoa_in_qaoa.pdf
```

## 二、问题的物理直觉（本线的核心）

固定变量 x_A=1 后，`J_AB·x_A·x_B` 退化为 `J_AB·x_B` —— 边权重**叠加到 B 的对角线**（线性项），
信息不消失而是「传播」。所以用**链表图**（QuboNode 双向链表 + neighbor 指针字典）而不是矩阵：
消元 O(deg)、克隆 O(剩余边)、提取子图 O(k+k²)。

## 三、已知边界（别重复踩）

- **60 变量三策略平手（~82%）**：瓶颈不在投票策略，在**消元错误传播**——单轮固定正确率 80%，
  3 轮后 (0.8)³≈51%。回溯机制才是最高优先级，但一直没做。
- **80 变量**：固定 10 轮 67.0% / 动态投票 71.0% / 动态+增强 71.5%；固定 10 轮方差最小（±1.3%），
  说明它**稳定地错在同一个局部最优**。
- **策略选择法则**：N≤40 固定 10 轮；N≤70 固定 10 轮 + 增强；N>70 动态 + 增强。
- **加速比**：迭代消元 vs 整问题差分进化 = 50–55×。
- 数据规模：12865 变量 / 约束矩阵 ~370 万非零（`data\*.npz`）。

## 四、怎么跑

```bash
# 单跑一个变体（每个文件底部都有 __main__ 自测）
python "D:\玻色\合并退火\sa_versions\sa_iterative_v6mp.py"

# 规模对比（结果写 tests\ 下的 *_result.txt / *_log.txt）
python "D:\玻色\合并退火\tests\compare_n1000_v2.py"
```

导入约定：所有脚本用 `sys.path.insert(0, r'D:\玻色\合并退火')` 找基座，**不依赖当前工作目录**。

## 五、与另一条线的关系

`合并退火` 与 `下三角算法` 是同一课题下的两条独立路线，唯一交叉点是：
`下三角算法\tests\miplib_qubo\run_{qubo,hybrid,warm}_sa.py` 会 `sys.path` 引入本目录的
`qaoa_versions` / `sa_versions` 作为子问题求解器 —— **本目录改名或搬家会影响它**。
