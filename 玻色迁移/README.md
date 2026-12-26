# 玻色量子（开物 / Kaiwu）适配迁移

把「下三角算法」编码出的 QUBO / HUBO 适配到玻色量子相干光量子计算机的
Kaiwu SDK（`pip install kaiwu`，1.4.4，Python 3.10）。

## 文件

- `kaiwu_adapter.py` —— 核心适配层：QUBO 矩阵 / Ising 变换 / Kaiwu QuboModel 构建，
  惰性 import kaiwu，纯 numpy 的部分可独立单测。
- `demo_synthetic.py` —— 用一个合成 QUBO 走通「Kaiwu 经典 SA / 穷举」并对照能量，验证 SDK 可用。
- `probe_kaiwu.py` —— 打印 `kaiwu` 各子模块（classical/cim/preprocess/hobo）的真实 API 面，
  用于按运行期枚举确认接口（不照文档猜）。
- `.venv/` —— 独立 Python 3.10 虚拟环境（kaiwu 只支持 3.10/3.12/3.14，主环境是 3.10.1 可直接用，
  但为避免 kaiwu 把 numpy 升到 2.2.6 干扰算法库，隔离出独立环境）。

## 运行

```
.venv/Scripts/python.exe demo_synthetic.py
```

真机提交（需要 platform.qboson.com 的 user_id / sdk_code，放环境变量，勿写进仓库）：

```
kw.license.init(user_id=..., sdk_code=...)
```

## 两个前置事实（务必先读）

1. **QUBO 来源的 av_orig 乱序 bug**：`hybrid_build.py` / `hubo_build.py` / `simplex_build.py`
   的 `use_raw` 分支把 MPS 文件序的 `inst.av_orig` 用排序后的 `ri/ci` 重排，系数会错配。
   迁移上真机前必须先修掉（改用 `inst.av_r * inst.scale[inst.ri_r]`），否则喂进去的 QUBO 是错的。
   `qubo_build.py`（一元松弛）不受影响。
2. **机器是二阶 Ising/QUBO**：HUBO（高阶项）要经辅助变量二次化（Rosenberg）降阶，
   Kaiwu 自带 `kw.hobo.HoboModel` + `reduce()`；int8 耦合精度限制罚系数 λ 的动态范围。
