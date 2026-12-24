# OracleMachine · socsim（社会沙盘）

个人思想实验用的社会模拟器：输入 YAML **场景卡**（技术卡 / 政策卡）+ 参数包，输出「基准 vs 反事实」的确定性推演与一份离线自包含 HTML 报告。

> **定位**：`socsim` 是**条件情景算术**，不是预测机器，也不输出“发现”式结论。它只回答：“**在显式假设 A 下**，政策/技术 P 的条件推演长什么样、对哪些假设敏感、哪些机制在起作用。” 账平 ≠ 模型正确；未做外部验证；不可外推。

## 当前状态：M0 + M1 + M1.5（证据与语义层）+ M2a（中观内核最小可用版）已完成

| 里程碑 | 内容 | 状态 |
|---|---|---|
| **M0** 脚手架 + 数据可行性 | 项目骨架 / CLI 骨架；参数 schema（四类 registry、`free` 恰好 19 个、15 类卡片模型）；场景校验（错误一次列全、退出码 2）；mini_slice 参数包 + 3 个示例场景；数据可行性工具（IPF 合成、五等分→十等分参数化拟合、暴露度覆盖率、验收阈值）；数据清单模板 | ✅ |
| **M1** 垂直切片（3 行业 × 6 职业组） | 归一化嵌套 CES 生产函数（σ_L / ρ / σ / κ）、`ad`（AI 要素份额，E 束成本份额）、滞后 `ad` 的 TFP 互补项；**基期闭式校准**（权重 = 基期成本份额）+ 基期 KKT 校验（<1e-5）；切片配给与规则 R（无投资）；切片需求（`C` 残差导出、`NX`/`G` 份额、`policy.gov_spending` 卡）；会计恒等式 **I3 / I4 / I10 / I12** 每季断言（相对残差 <1e-8，超限即抛 `InvariantViolation`）；切片 runner（确定性、`config_hash` 覆盖完整 pack+scenario）；`socsim run` 产出 parquet / `resolved_config.json` / `report.html`；消融钩子——通道 1「替代」（`ω→0` + 冻结 TFP 互补项），`T / A_k / I = T − A_k`；最小自包含 HTML 报告（内嵌 JSON、数据绑定、离线、转义防注入）；60 季性能实测约 11 ms；M1 门禁记录见 [`docs/m1_gate.md`](docs/m1_gate.md) | ✅ |
| **M1.5** 证据与语义层 | 历史观测契约 `ObservationSet` + `socsim replay`（基期锚点回放、calibration/holdout 分离、pending 指标不比较）；政策卡 `implementation: {realization_rate, lag_quarters}`（执行约束，η^impl 不等于配给 ξ）；`theory_commitment` + `h_base` 劳动时间账 + `value_choice` 报告节；消融新增「互补-生产率」通道；`socsim proposal validate` 模型提案校验入口 + `resolved_config.json` 运行清单。**仍为 M1 切片**：动态历史事件回放待 M2 | ✅ |
| **M2a** 中观内核最小可用版 | `pack schema_version=2` + M2 data 块（`consumption`/`investment`/`tax`/`deciles`/`demography`/`skill_distance`/`markup`/`industry_growth`）+ 24 个 M2 固定标量；新 [meso.py](src/socsim/meso.py)：技术块（θ/q_A/α(t)/g_i）、生产与规则 R（投资回写/`r'_j`）、联合成本最小化求解器（[cost.py](src/socsim/mechanisms/cost.py)，SLSQP+基期权重 KKT 校准）、工资/价格、简化劳动市场（参与/匹配/流动）、分位账本+LES、税收/转移/债务与 I1–I14（I9 除外）断言；`socsim run --engine meso` / `socsim replay --engine meso`；中国 2024 回放可比较失业率（5.15% vs 5.1%）。**未完成项见下**：长期 K* 仍为比例近似、劳动流/再培训为简化版、仅 `policy.gov_spending` 生效、无融资固定点、未做 6 通道消融与稳定性门禁 | ✅（M2a） |

**测试**：`uv run pytest -q` → **130 passed**。M1 切片固定相对价格 `p≡1` 与固定工资/就业/资本；切片数值为示意（非官方）；`h_base`（中国包 44h/周、mini_slice 示意 40h/周）为 C 级测量选择先验（非官方统计）。升级提示：pack 现需包含 `h_base` 固定参数；M2 数据块为 C 级占位（非官方校准）。

## 快速开始

```bash
# 环境（Python ≥3.11；uv 管理）
uv venv
uv pip install -e ".[dev]"

# 校验场景卡（合规 → OK；不合规 → 逐条 ERROR + 退出码 2）
uv run socsim validate scenarios/examples/01_slice_gov_spending.yaml

# 运行切片并生成报告
uv run socsim run scenarios/examples/01_slice_gov_spending.yaml -o runs/slice_demo
#   → runs/slice_demo/{resolved_config.json, results_meso.parquet, report.html}

# 历史回放：运行场景并与观测比对（基期锚点复现，非外部验证）
uv run socsim replay scenarios/examples/06_china_replay_2024.yaml packs/china_coarse/history/2024_base.yaml -o runs/replay_demo
#   → runs/replay_demo/{replay.json, resolved_config.json, results_meso.parquet, report.html}

# 测试（-s 可看到 [perf] 行）
uv run pytest -v -s
```

示例场景：`scenarios/examples/00_slice_baseline.yaml`、`01_slice_gov_spending.yaml`（+5pp 政府购买）、`02_slice_gov_spending_negative.yaml`（-5pp）、`03_china_baseline.yaml`（中国粗颗粒包基准）、`04_china_gov_spending.yaml`（中国 +5pp 政府购买）、`05_china_gov_spending_impl.yaml`（+5pp，50% 执行率 + 2 季滞后）、`06_china_replay_2024.yaml`（2024 回放基线）。

```bash
# 中国粗颗粒包（10 行业 × 12 职业组）
uv run socsim validate scenarios/examples/03_china_baseline.yaml
uv run socsim run scenarios/examples/04_china_gov_spending.yaml -o runs/china_gov
#   → 2024 基准：ΣY0 = 33.7 万亿元/季（≈134.9 万亿元/年）；+5pp 政府购买首季约 1.69 万亿元/季需求落空（配给）

# 执行约束演示（实现率 0.5 + 2 季滞后）
uv run socsim run scenarios/examples/05_china_gov_spending_impl.yaml -o runs/china_gov_impl

# M2a 中观内核（动态价格/工资/劳动/财政/分位账本）；默认仍为 M1 切片
uv run socsim run scenarios/examples/00_slice_baseline.yaml --engine meso -o runs/meso_demo
uv run socsim replay --engine meso scenarios/examples/06_china_replay_2024.yaml \
  packs/china_coarse/history/2024_base.yaml -o runs/replay_meso_demo
```

## 中国粗颗粒参数包（`packs/china_coarse/`）

把机器的“社会”初始化成当前中国：**10 行业组 × 12 职业组 = 120 单元**。

- `packs/china_coarse/pack.yaml`：由 `scripts/build_china_pack.py` 生成（改锚点后重跑即可复现）。
- `packs/china_coarse/SOURCES.md`：每个锚点的来源、口径、推导步骤与已知限制。
- 锚点（基准年 2024）：就业**结构**取 2020 七普长表样本占比（行业大类 4-4、职业中类 4-6），总量按 2024 年全国就业 73,439 万缩放，经 **IPF** 合成 10×12 就业矩阵；行业工资取 2024 城镇非私营分行业平均工资（表 4-12）并交叉职业溢价，整体缩放使总工资 = 52%×GDP（劳动报酬份额锚）；Y0 = 分行业增加值份额（2023 表 3-6）× 2024 GDP/4、K^C 由“劳动份额 52%”反解；政府消费 16.63%、净出口 2.84%（支出法 GDP 表 3-10/3-11）；AI 暴露度为文献代理（Frey–Osborne + Eloundou 等权平均 × 行业调制，C 级先验）。
- 用它跑切片得到：基期 ΣY0 = 337,271 亿元/季（= 134.9 万亿元/年，与 2024 GDP 对齐）、u=1、ξ=1；`+5pp 政府购买`时首季约 1.69 万亿元/季需求落空（`ED`），政府购买实现额 < 计划额。
- **注意**：这是“锚点包”不是官方校准；默认内核仍是 M1 切片（固定价格/工资/就业/资本），`--engine meso` 可运行 M2a 中观最小可用版（动态价格/工资/劳动/财政/分位账本），但 M2 完整门禁（联合长期 K*、完整劳动流、融资固定点、6 通道消融、稳定性）尚未全部通过。

## 场景卡（M1 支持范围）

```yaml
name: "slice: +5pp gov spending"
pack: mini_slice
seed: 42
horizon: { start_year: 2025, years: 2 }     # 1–50 年；>20 年告警
cards:
  - type: policy.gov_spending
    delta_gdp_share: 0.05                   # [-0.1, 0.1]，占潜在产出
    start_year: 2025                         # 半开区间 [start, start+years)
    implementation:                          # 可选：执行约束
      realization_rate: 0.5                  # [0,1] 实际执行率（η^impl；默认 1）
      lag_quarters: 2                        # [0,8] 延迟季度（默认 0）
```

- 同字段多卡：按出现顺序**后者覆盖前者**（last-wins；当前实现尚未写覆盖日志，M6 补）。
- CLI 退出码：`0` 成功；`2` 校验失败（坏 YAML / schema / 未知参数 / 未实现卡片 / 越界等，一次列全）；`3` 运行期不变式失败（`InvariantViolation`）；`4` 内部错误。
- **M1 仅实现 `policy.gov_spending` 的行为**；其余 14 类卡片已建 schema，`validate` 会报“M6 前未实现”；`counterfactuals` 同样报未实现；`packs/china_coarse/pack.yaml` 已存在（锚点包 v0.1，非官方校准；完整填数与标定属 M4）。

## 目录结构

```
packs/
  mini_slice/pack.yaml              # M1 切片参数包（3 行业 × 6 职业组，示意数值）
  china_coarse/pack.yaml            # 中国粗颗粒参数包 v0.2（10 行业 × 12 职业组，含 M2 data 块；锚点见 SOURCES.md）
  china_coarse/SOURCES.md           # 来源 / 推导 / 限制
  china_coarse/history/2024_base.yaml # 2024 基期锚点观测（calibration）+ 失业率 holdout（pending）
  china_coarse/fixtures/*.yaml      # M0 数据可行性工具 fixtures（示意数据，非官方）
scenarios/examples/*.yaml           # 示例场景（切片 3 个 + 中国包 4 个）
scripts/build_china_pack.py         # 中国粗颗粒包建包脚本（IPF / 工资 / 暴露度 / 资本 / 参数）
src/socsim/
  schema.py                         # 四类参数 registry / 15 类卡片 / Scenario / Horizon
  pack.py                           # 加载 / 校验 / 频率换算 / 覆盖规则
  cells.py                          # Grid / CalibratedBase / 基期闭式校准
  mechanisms/production.py          # 归一化 CES / ad / TFP / Y^act / 切片配给(规则 R)
  mechanisms/demand.py              # 切片需求（C 残差 / NX / G / gov_spending 卡）
  accounting.py                     # I3 / I4 / I10 / I12 断言（相对残差 1e-8）
  runner.py                         # 切片 runner（确定性 / config_hash / 序列记录）
  meso.py                           # M2a 中观内核 runner（技术/生产/规则 R/劳动/价格/财政/分位）
  mechanisms/cost.py                # M2 联合成本最小化求解器（SLSQP，多初值）
  ablation.py                       # 消融钩子（替代 / 互补-生产率）
  replay.py                         # 历史观测契约 / 回放比对 / 指标 extractor
  proposal.py                       # 模型提案 schema / 受校验入口（不执行）
  datafeas.py                       # IPF / 十等分拟合 / 暴露度覆盖率 / 验收阈值
  report/                           # build.py + template.html.j2（自包含离线 HTML）
  cli.py                            # socsim validate / run / replay / proposal
tests/                              # 130 个测试（pytest）
docs/
  superpowers/specs/2026-12-21-social-simulator-design.md   # 设计文档 v0.4.2
  superpowers/plans/2026-12-21-socsim-m0-m1-foundation.md   # M0+M1 实施计划（14 任务）
  data_inventory.md                 # M0 数据清单（来源 / 年份 / 状态 / 等级）
  m1_gate.md                        # M1 门禁记录与性能实测
```

## 文档

- **设计文档 v0.4.2**（经 5 轮 12 份独立审查修订）：[`docs/superpowers/specs/2026-12-21-social-simulator-design.md`](docs/superpowers/specs/2026-12-21-social-simulator-design.md)
  - 核心约定：全实际量模型（无名义量/货币/通胀）；恒等式相对残差 <1e-8；独立消融反事实 + 显式交互项；校准 = 闭式基期成本份额；参数四类 registry；先验带与“先验内稳定性”而非点预测。
- **M0+M1 实施计划**：[`docs/superpowers/plans/2026-12-21-socsim-m0-m1-foundation.md`](docs/superpowers/plans/2026-12-21-socsim-m0-m1-foundation.md)
- **M1 门禁记录**：[`docs/m1_gate.md`](docs/m1_gate.md)

## 已知边界与限制（M1 / M1.5 阶段）

- 切片固定 `p≡1`、固定工资/就业/资本；成本最小化、工资、劳动市场、财政、分位账本、微观采样人口层、不确定性（LHS/PRCC）、完整 10×12 网格等均属后续里程碑（M2–M5）。
- 仅 `policy.gov_spending` 卡可运行；其余卡片与 `counterfactuals` 会在 `validate` 阶段报“未实现”。`implementation` 字段目前只被 `policy.gov_spending` 消费（η^impl，区别于供给配给实现率 ξ）。
- 历史回放 v0 只覆盖基期锚点复现（`calibration`）；`holdout` 失业率标 `model_support: pending`、不参与比较；动态历史事件回放需要 M2 的价格/工资/就业/财政机制与年度快照包。
- 理论承诺 v0.1 只输出 `theory_commitment`、`value_choice` 标签、`h_base` 劳动时间账和劳动/资本收入份额；`capital_share = GOS/Y` **不是剥削率**；劳动价值/转形、剩余价值率、阶级/所有权拆分待 IO 价格与所有权数据（theory v0.2）。
- `socsim proposal validate` 只校验提案 schema 与目标 registry，不执行、不合并；LLM 生成入口不在核心运行回路。
- **M2a 已知简化**：`run_meso` 的长期 `K*` 目标按产出比例近似（尚未做长期联合成本最小化）；劳动市场为守恒简化版（匹配按空缺比例，无技能距离/三源份额/再培训/完整 I2 流量表）；初始直接税表有内部标定乘子（使基期 LES 消费匹配 C0）；仅 `policy.gov_spending` 生效、无融资固定点（tax/cut/mixed）与 6 通道消融；尚未做 M2 稳定性/性能门禁，`--engine meso` 60 季成本求解明显慢于 100 ms 目标。完整 M2 需继续补齐（见路线图）。
- 切片数值与 fixtures 均为**示意**（非官方数据）；`docs/data_inventory.md` 记录了官方来源与待取数状态；`h_base` 为中国包 44h/周 / mini_slice 40h/周，属 C 级测量选择先验。

## 路线图（M2–M7，同一份设计文档）

- **M1.5（已完成）**：历史观测契约与 `socsim replay`（基期锚点 + holdout/pending 分离）；`implementation`（realization_rate / lag_quarters）执行约束；`theory_commitment` / `h_base` 劳动时间账 / `value_choice` 报告节；互补-生产率消融通道；`socsim proposal validate` 与运行清单。动态历史事件回放随 M2 接入。
- **M2a（已完成最小可用版）**：M2 pack data 块 + meso runner：技术块、生产/规则 R、短跑联合成本最小化（`cost.py`）、价格/工资、简化劳动市场、分位账本/LES、财政与 I1–I14（I9 除外）断言；`--engine meso` 可从 2024 回放比较失业率。
- **M2（完整中观内核）**：在 M2a 基础上补齐长期联合成本最小化（`K*`）、完整劳动市场（三源候选池/技能距离/再培训/完整 I2 流量/再培训年龄带）、全部政策卡与整季融资固定点（tax/cut/mixed/earmark）、6 通道消融与 Shapley、M2 稳定性/性能门禁。
- **M3 微观配额采样层**：先 1 后余数配额、层内 raking 权重、整数事件、空层补充与重定龄、末位保护、固定 N、抽样噪声、I9 门禁。
- **M4 参数包与校准**：`china_coarse` 填数、`g^w` 与中心值标定（中性 `Def/Y=0`）、留出对照、反演一致性/唯一性、体检。
- **M5 不确定性、稳定性与追踪**：LHS/MC（meso-only, 400）、PRCC+bootstrap、结构网格、方向测试、稳定性硬门禁、依赖追踪、MC 预算硬门禁。
- **M6 场景 DSL 完整 + 示例**：15 类卡全实现、`counterfactuals`、sanity 指标、`uncertainty: keep` / `monte_carlo` / `scope` 等 DSL 全集、17+ 示例。
- **M7 报告、CLI 与收尾**：0–9 节完整报告、数据字典、局限卡、数据绑定/离线/交互测试、README、性能定稿、端到端回归。
- **M0/M1 终审遗留（deferred minors → M2/M4/M6 处理）**：DSL 全集字段（`uncertainty: keep`、`monte_carlo`、`scope`、`instrument` 约束等）；季度编码 `year*4+q` 与 checks 0-based 标签统一；`datafeas` 拟合健壮性（`res.success`、偏斜输入）；CLI 写工件阶段异常映射（4）；顶层非字符串键 YAML；`eta=1` 零值边界等。

## 开发约定

- 依赖：`pydantic>=2.7, numpy>=1.26, scipy>=1.11, polars>=0.20, PyYAML>=6.0, Jinja2>=3.1`；dev `pytest>=8.0`（见 `pyproject.toml` / `uv.lock`）。
- 全实际量（基期不变价、相对价格归一）；恒等式每季断言相对残差 <1e-8；机制内数值求解容差 1e-11；同 `(scenario, seed)` 逐位一致。
- 报告离线：`report.html` 单文件、内嵌 JSON 数据、无任何 `http(s)` 外链；场景名等进入 JSON/HTML 前均转义。

## License

[MIT](LICENSE) © 2026 Hab1nA
