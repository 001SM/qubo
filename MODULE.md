# 模块 ⑤ 算法研究 —— `D:\玻色`

**一句话**：组合优化（QAP / MIPLIB）的**量子编码与求解算法**研究。
2026-10-01 已按研究方向拆成两条**互不干扰**的线，各自一个子目录。

```
D:\玻色\
├─ 合并退火\      QAOA-in-QAOA 迭代消元 + 自研 SA 变体（V1/V4/V5/V6/V6MP）及对比实验
├─ 下三角算法\    一元松弛 + 下三角装配编码（MIPLIB / QAP → QUBO / HUBO）及其验证
├─ docs\          项目级公共材料（非某条线）：contracts\（法务）、requirements1.txt、
│                 任务.doc、结项报告.doc
├─ MODULE.md      本文件（总壳）
└─ MEMORY.md      跨两条线的共同铁律与未决项
```

| 子目录 | 做什么 | 规模 | 自有说明 |
|---|---|---|---|
| `合并退火\` | 把大问题切成 ≤K 变量子图，多轮**随机分区 + 合并图**投票 → 固定变量并消元 → 循环；子问题求解器用 SA | 4.8M / 200 文件 | `合并退火\MODULE.md`、`MEMORY.md` |
| `下三角算法\` | 不等式约束 → QUBO/HUBO 的**一元松弛 + `min_y` 闭式消元 + 下三角装配**；MIPLIB 与 QAP 两个题库 | 679M / 567 文件 | `下三角算法\MODULE.md`、`MEMORY.md` |

## 两条线怎么分界

- **按「问题」分**：合并退火 = *怎么解*（迭代消元 / 分区 / 合并 / 投票算法本身）；
  下三角算法 = *怎么编码*（约束 → 罚项 → QUBO/HUBO 的数学构造）。
- **唯一交叉点**：`下三角算法\tests\miplib_qubo\run_{qubo,hybrid,warm}_sa.py` 会
  `sys.path` 引入 `合并退火\{qaoa_versions, sa_versions}` 当子问题求解器。
  **合并退火改名或搬家会打断它们**（当前路径已同步修正、导入已验证）。
- 除此之外两条线**零共享代码、零共享数据**：各自的 `data\`、`tests\`、`docs\`、`experiments\` 独立。

## 短路径入口（junction）

| 路径 | 指向 |
|---|---|
| `D:\qap_run`  | `D:\玻色\下三角算法\tests\qaplib` |
| `D:\hubo_run` | `D:\玻色\下三角算法\tests\miplib_qubo` |

外部数据：`D:\miplib_ascii`（MIPLIB 原始 `.mps`，CBC 读不了非 ASCII 路径）。

## 拆分是怎么做的（2026-10-01）

- 脚本：会话工作区 `WorkBuddy\2026-10-01-15-57-28\split_bose.py`（先 dry-run 看归属，`--apply` 执行）
  + `verify_split.py`（编译 / sys.path 目标存在性 / 导入 三重验证）。
- **路径改写按「路径真值」而非按文件归属**：`D:\玻色\tests\miplib_*` 与 `D:\玻色\tests\qaplib`
  一律指到下三角侧，其余 `tests\`、`sa_versions`、`qaoa_versions`、`experiments` 指到合并退火侧。
- **同时处理单反斜杠与双反斜杠两种写法**：`'D:\玻色\tests\x'` 里的 `\t` 是 Tab，
  而 `'D:\\玻色\\tests\\x'` 才是字面路径 —— 混用会把字符串弄坏。见模块级 `MEMORY.md`。

## 验收记录

- 134 个 `.py` 全量语法编译 **0 错**；`sys.path` 绝对目标目录 **0 缺失**；
  13 个关键模块导入 **13/13 通过**（含跨线：下三角的 hubo_classic / hubo_build 等成功引用
  合并退火的实现在其自己声明的绝对路径下解析）。
