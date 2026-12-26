# MEMORY —— 合并退火（QAOA-in-QAOA 迭代消元 + SA 变体）

> 全量细节在 `docs\PROJECT_MEMORY.md`、`docs\CHAT_LOG.md`、`docs\experiment_log.md`。此处只留跨会话关键项。

## 关键事实

- **基座不能动**：`qaoa_iterative_v3.py` 在根目录，`sa_versions\*` 全部 `from qaoa_iterative_v3 import ...`。
  搬家必须同步改 `sys.path.insert(0, r'D:\玻色\合并退火')`。
- **变体谱系**：V1 基础（固定 20 轮）→ V4 动态投票 + 指数增强 → V5 保守（门槛 0.95）
  → **V6 = 随机分区 + 合并图**（论文 QAOA2 机制，子图 ≤max_qubits=20）→ **V6MP = V6 多进程并行**。
- **V6 合并图公式**：`W̃_ij = Σ_{u∈V_i, v∈V_j} J_uv·(2x_u-1)·(2x_v-1)`；
  转 {0,1} QUBO：`linear[i] = -2Σ_{j≠i}W̃_ij`、`quad[i,j] = 4W̃_ij`；对合并图跑 SA 得翻转标志 f。
  V6MP 参数：`N_REPEATS=100 / SUB_SA_RUNS=100 / MERGE_SA_STEPS=100`。
- **数据**：`data\A_obj1.npz` + `data\A_constraint_old.npz`（12865 变量、~370 万非零）。
  `qaoa_iterative_v3.load_ising_data(data_dir=...)` 默认参数是旧路径，调用点显式传 `r"D:\玻色\合并退火\data"`。
- **性能数字**：60 变量天花板 ~82%（三策略平手）；80 变量 67%→71.5%；加速比 50–55×。

## 铁律

1. **充分利用 CPU 并行，不串行**（用户明确要求）；V6MP 就是为跑满多核写的。
2. **实验分别运行、以日志记录**；长跑期间只做状态检查，**不中断运行、不随意改算法逻辑**。
3. **不轻信退出码，只认副作用与数据**；结论要能复现。
4. 本机 WMI 进程计数器是坏的；CPU 占用用 `Get-Process TotalProcessorTime` 差分算。
   遇到「后台任务变慢」，先怀疑用户自己在跑的多个 `sa_iterative_v6mp` / 对比脚本打满 8 逻辑核。

## 未决 / 待办

- **回溯机制**（最高优先级）：固定后若全局能量不升反降就撤销最近固定 —— 这是 60 变量卡在
  ~82% 的根因解药，至今未做。
- **图划分替代随机洗牌**：谱聚类 / METIS。
- **置信度结合边权重绝对值**，而不只看投票比例。
- **QAOA 真跑**：修 MindQuantum API（Windows 上不稳，v2 起一直用 scipy 差分进化代跑）。
- V5 之后的命名有点乱（compare_v8 / v8b / v7 都存在），动手前先确认哪一代是活的。
