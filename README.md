# OracleMachine · socsim（社会沙盘）

个人思想实验用的社会模拟器：输入 YAML **场景卡**（技术卡 / 政策卡）+ 参数包，输出「基准 vs 反事实」的确定性推演与一份离线自包含 HTML 报告。

> **定位**：`socsim` 是**条件情景算术**，不是预测机器，也不输出“发现”式结论。它只回答：“**在显式假设 A 下**，政策/技术 P 的条件推演长什么样、对哪些假设敏感、哪些机制在起作用。” 账平 ≠ 模型正确；未做外部验证；不可外推。

## 当前状态：M0 + M1 + M1.5（证据与语义层）+ M2（中观内核）+ M2.5（现实主义层）+ M2.6（第二轮细化）+ M2.7（家庭债务存量）+ M2.8（家庭金融资产）已完成

| 里程碑 | 内容 | 状态 |
|---|---|---|
| **M0** 脚手架 + 数据可行性 | 项目骨架 / CLI 骨架；参数 schema（四类 registry、`free` 恰好 19 个、15 类卡片模型）；场景校验（错误一次列全、退出码 2）；mini_slice 参数包 + 3 个示例场景；数据可行性工具（IPF 合成、五等分→十等分参数化拟合、暴露度覆盖率、验收阈值）；数据清单模板 | ✅ |
| **M1** 垂直切片（3 行业 × 6 职业组） | 归一化嵌套 CES 生产函数（σ_L / ρ / σ / κ）、`ad`（AI 要素份额，E 束成本份额）、滞后 `ad` 的 TFP 互补项；**基期闭式校准**（权重 = 基期成本份额）+ 基期 KKT 校验（<1e-5）；切片配给与规则 R（无投资）；切片需求（`C` 残差导出、`NX`/`G` 份额、`policy.gov_spending` 卡）；会计恒等式 **I3 / I4 / I10 / I12** 每季断言（相对残差 <1e-8，超限即抛 `InvariantViolation`）；切片 runner（确定性、`config_hash` 覆盖完整 pack+scenario）；`socsim run` 产出 parquet / `resolved_config.json` / `report.html`；消融钩子——通道 1「替代」（`ω→0` + 冻结 TFP 互补项），`T / A_k / I = T − A_k`；最小自包含 HTML 报告（内嵌 JSON、数据绑定、离线、转义防注入）；60 季性能实测约 11 ms；M1 门禁记录见 [`docs/m1_gate.md`](docs/m1_gate.md) | ✅ |
| **M1.5** 证据与语义层 | 历史观测契约 `ObservationSet` + `socsim replay`（calibration/holdout 分离、pending/active 指标、季度/年度期间对齐）；政策卡 `implementation: {realization_rate, lag_quarters}`；`theory_commitment` + `h_base` 劳动时间账 + `value_choice` 报告节；消融「互补-生产率」通道；`socsim proposal validate` + 运行清单 | ✅ |
| **M2** 中观内核（全网格 10×12） | `pack schema_version=2` + M2 data（`consumption`/`investment`/`tax`/`deciles`/`demography`/`skill_distance`/`markup`/`industry_growth`/`io`/`ownership`）+ 24 个 M2 固定标量；[meso.py](src/socsim/meso.py)：技术块（θ/q_A/α(t)/g_i/κ_i/ν_i/x_t）、生产与完整规则 R（投资回写/`r'_j`/分位消费缩放）、短长期联合成本最小化（[cost.py](src/socsim/mechanisms/cost.py)，SLSQP + 多初值 + 基期 KKT）、价格/工资、完整劳动市场（三源候选池/技能距离/再培训/I2 流量）、确定性分位账本 + LES、税收/转移/债务 + 整季融资固定点（tax/cut/mixed）与 earmark；全部 15 类场景卡（[meso_policy.py](src/socsim/meso_policy.py)）；6 通道消融 + Shapley（[ablation.py](src/socsim/ablation.py)）；I1–I8、I10、I12–I14（I9 微观层与 I11 跨运行消融不适用）每季断言与中性基线稳定性/性能门禁；理论 v0.2 劳动价值/剩余价值率/阶级所有权账（[theory_v02.py](src/socsim/theory_v02.py)）；LLM 提案生成器（[llm_proposal.py](src/socsim/llm_proposal.py) + `scripts/propose_with_llm.py`）；`socsim run/replay --engine meso`；中国 2024 回放 calibration 14 条全部比较（平均相对误差 ~0.17%），失业率 5.14% vs 5.1% | ✅ |
| **M2.5** 现实主义层（可选，`pack.data.realism` 启用） | [realism.py](src/socsim/realism.py)：二元经济（正式网格 + 小农家庭：土地约束 `Y_p∝P^0.7`、自给/市场销售、迁移与回流、吸收上限）；工资—生产率—分配冲突（劳动份额目标、城市化/产业后备军内生目标、失业 gap、非对称粘性、工资偿付能力上限）；劳动市场（三源匹配/技能距离/摩擦离职/裁员上限/劳动囤积/参与率上限 88%/职业替代弹性 0.5/稳健 SLSQP 热启动/有限小农吸收）；投资（适应性预期、解析 K*、维护投资下限 85%、投资率上限 40%、可选 AR(1) 冲击）；财政（逆周期 stabilizer、支出下限、债务目标/反馈）；技术—人口—资源（TFP/技术/人口递减路径、资源存量/效率/稀缺弹性、AI 因子置零）；固定相对价格实际量模型 `p≡1`；`plausibility_gates` 合理性门禁；可选随机冲击 + 种子化集合脚本。USSR v0.2+ 包启用该层（当前 v0.5）；旧包保持 M2 行为 | ✅ |
| **M2.6** 第二轮审计细化 | 修复劳动份额目标被基期份额稀释（`w_target` 显式乘 `share_target/base_labor_share`，离散平滑下终值接近目标、差约 0.6pp）；Engel 一致 LES 边际预算份额（农业 0.18/工业 0.27/服务 0.55，γ 反解保持基期消费构成与 60% 生存底线）与政府支出构成先验（不再等于增加值份额）；产业后备军系数 0.30→0.10 抑制工资-led 需求的高失业正反馈；USSR 包 **v0.3**；200 年轨迹劳动份额 **52.4–59.25%**、失业率 **4.3–8.53%**、农业占比 **50→15.5%**（最低 12.2%）、服务业 **30→55.2%**、全门禁通过；8 路径集合 **8/8** 通过。审计见 [`docs/m26_secondary_audit.md`](docs/m26_secondary_audit.md) | ✅ |
| **M2.7** 家庭债务存量与信贷约束 | 家庭负储蓄显式化为债务存量（初始 0；利息 `r·D` 付给国家银行/政府并保持 I5/I7 闭合；正储蓄偿还；上限 0.60×年化可支配收入）；启用利润—投资渠道（敏感度 0.8/目标 0.42）稳定低目标集合路径；I5 债务流量/I12/`household_debt_bounded` 门禁；USSR 包 **v0.4**；200 年轨迹：家庭债务 1929Q3 金额峰值 224.8 亿元（比率峰值 51.3% 在 1928Q4）→1934Q4 归零；实际产出 343.3→38,044、劳动份额 52.4–59.71%、失业峰值 7.91%、门禁 **8/8** 通过。见 [`docs/m27_household_debt.md`](docs/m27_household_debt.md) | ✅ |
| **M2.8** 家庭金融资产、储蓄倾向与投资余额闭合 | 补全家庭部门资产负债表资产端并修正强制储蓄：`household_assets` 存量（储蓄/银行债权）、净金融资产 `F=A−D` 闭合 `F_next=F_prev+S_h−erosion`；资产利息 `r·share`（≈1%/年）由企业 NOS 支付并计入应税收入；储蓄率从 1922 基期负值按 8 年向 **4%/年**（每季按季度收入储蓄 0.04，年储蓄/年收入=4%）过渡；生命周期财富年消费率 4%；**投资作为消费/政府后的剩余**（上限 `Ypot_f(L_full)+p·Qm`），总超额需求缺口由 ~24%（M2.7 审查探针；v0.4 归档未含 xi）降至 **2%–3.2%**（残差为就业—产能缺口+部门错配，仍含强制储蓄，已披露）；利润—投资敏感度 0.8→**1.2** 稳定低目标集合；I5 改为 F 闭合、I12 增加 A 非负与 `A·D=0`；USSR 包 **v0.5**；200 年轨迹：家庭债务 1928Q1 金额峰值 133.0 亿元（比率峰值 32.7% 在 1927Q3）→1933Q4 归零；家庭资产 0→127,432 亿元（3.32×季度 GDP ≈0.83×年化 GDP）；实际产出 343.3→38,403、劳动份额 52.41–59.46%、失业峰值 8.96%、门禁 **8/8** 通过。见 [`docs/m28_household_assets.md`](docs/m28_household_assets.md) | ✅ |

**测试**：`uv run pytest -q` → **188 passed**。M1 切片固定相对价格 `p≡1` 与固定工资/就业/资本；M2 数值以 C 级占位数据（io/ownership/分位表/消费投资参数等）初始化，非官方校准；`h_base` 中国包 44h/周、mini_slice 40h/周，为 C 级测量选择先验。升级提示：pack 现需包含 `h_base` 与 M2 data 块；M2.5 仅对含 `data.realism` 的 pack 启用。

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

示例场景：`scenarios/examples/00_slice_baseline.yaml`、`01_slice_gov_spending.yaml`（+5pp 政府购买）、`02_slice_gov_spending_negative.yaml`（-5pp）、`03_china_baseline.yaml`（中国粗颗粒包基准）、`04_china_gov_spending.yaml`（中国 +5pp 政府购买）、`05_china_gov_spending_impl.yaml`（+5pp，50% 执行率 + 2 季滞后）、`06_china_replay_2024.yaml`（2024 回放基线）、`07_ussr_1922_baseline.yaml`（1922 年苏联建国环境基线）。

```bash
# 中国粗颗粒包（10 行业 × 12 职业组）
uv run socsim validate scenarios/examples/03_china_baseline.yaml
uv run socsim run scenarios/examples/04_china_gov_spending.yaml -o runs/china_gov
#   → 2024 基准：ΣY0 = 33.7 万亿元/季（≈134.9 万亿元/年）；+5pp 政府购买首季约 1.69 万亿元/季需求落空（配给）

# 执行约束演示（实现率 0.5 + 2 季滞后）
uv run socsim run scenarios/examples/05_china_gov_spending_impl.yaml -o runs/china_gov_impl

# M2 中观内核（动态价格/工资/劳动/财政/分位账本）；默认仍为 M1 切片
uv run socsim run scenarios/examples/00_slice_baseline.yaml --engine meso -o runs/meso_demo
uv run socsim run scenarios/examples/06_china_replay_2024.yaml --engine meso -o runs/meso_china
uv run socsim replay --engine meso scenarios/examples/06_china_replay_2024.yaml \
  packs/china_coarse/history/2024_base.yaml -o runs/replay_meso_demo
# LLM 提案草稿（--dry-run 只打印 prompt；需要 SOCSIM_LLM_BASE/KEY/MODEL 才调用网络）
uv run python scripts/propose_with_llm.py china_coarse parameter sigma --dry-run
```

## 中国粗颗粒参数包（`packs/china_coarse/`）

把机器的“社会”初始化成当前中国：**10 行业组 × 12 职业组 = 120 单元**。

- `packs/china_coarse/pack.yaml`：由 `scripts/build_china_pack.py` 生成（改锚点后重跑即可复现）。
- `packs/china_coarse/SOURCES.md`：每个锚点的来源、口径、推导步骤与已知限制。
- 锚点（基准年 2024）：就业**结构**取 2020 七普长表样本占比（行业大类 4-4、职业中类 4-6），总量按 2024 年全国就业 73,439 万缩放，经 **IPF** 合成 10×12 就业矩阵；行业工资取 2024 城镇非私营分行业平均工资（表 4-12）并交叉职业溢价，整体缩放使总工资 = 52%×GDP（劳动报酬份额锚）；Y0 = 分行业增加值份额（2023 表 3-6）× 2024 GDP/4、K^C 由“劳动份额 52%”反解；政府消费 16.63%、净出口 2.84%（支出法 GDP 表 3-10/3-11）；AI 暴露度为文献代理（Frey–Osborne + Eloundou 等权平均 × 行业调制，C 级先验）。
- 用它跑切片得到：基期 ΣY0 = 337,271 亿元/季（= 134.9 万亿元/年，与 2024 GDP 对齐）、u=1、ξ=1；`+5pp 政府购买`时首季约 1.69 万亿元/季需求落空（`ED`），政府购买实现额 < 计划额。
- **注意**：这是“锚点包”不是官方校准；默认内核仍是 M1 切片（固定价格/工资/就业/资本），`--engine meso` 运行 M2 中观内核（动态价格/工资/劳动/财政/分位账本、全部 15 类卡、融资固定点与消融）。M2 数据块（含 io/ownership/分位表等）为 C 级占位先验，正式标定见 M4 路线。

## 1922 年苏联建国环境包（`packs/ussr_1922/`）

把机器的“社会”初始化为 **1922 年苏联建国时（NEP 初期）** 的粗颗粒历史环境：**10 行业组 × 12 职业组 = 120 单元**；v0.5 起启用 M2.5 现实主义层、M2.6 第二轮细化（工资目标对齐 + Engel/结构需求）、M2.7 家庭债务存量与 M2.8 家庭金融资产/储蓄倾向/投资余额闭合，把农业 ×“农业劳动者”单元（约 **4,137 万**）拆为小农家庭部门，与正式网格（约 **1,863 万** 就业）共同构成 6,000 万总就业。

- `packs/ussr_1922/pack.yaml`：由 `scripts/build_ussr_pack.py` 生成；来源、推导与限制见 [`packs/ussr_1922/SOURCES.md`](packs/ussr_1922/SOURCES.md)。
- 外部锚点（只使用 1922 年及之前的初始信息）：Maddison Project Database 2020 对 **1922 年起点** 的 GDP per capita **974** 2011 int$；1920 年人口约 136.8m，以一般 1.5%/年增长先验推到 1922 年约 **1.41 亿**（不使用 1922 年后普查）；GDP 约 **1,373 亿元 2011 国际元/年**（季度 343.3 亿元/季）；就业约 **6,000 万**（农业 75%）、正式部门劳动份额锚 50%、政府消费/GDP 12%、无 AI（暴露度 0.02、`ai_share_0=0.002`）、`io/ownership` 等 M2 数据为 C 级历史占位或一般先验。
- 运行：
  ```bash
  uv run socsim validate scenarios/examples/07_ussr_1922_baseline.yaml --engine meso
  uv run socsim run scenarios/examples/07_ussr_1922_baseline.yaml -o runs/ussr_slice
  uv run socsim run scenarios/examples/07_ussr_1922_baseline.yaml --engine meso -o runs/ussr_meso
  uv run socsim replay --engine meso scenarios/examples/07_ussr_1922_baseline.yaml \
    packs/ussr_1922/history/1922_base.yaml -o runs/ussr_replay
  # 200 年独立推演（M2.8–M2.5 现实主义层；无 1922 年后历史输入）
  uv run python scripts/run_ussr_1922.py --progress-every 80
  #   → runs/ussr_1922_200y_realism/{summary.json, trajectory.json, trajectory.csv, progress.log}
  ```
- M2.8 结果（200 年 = 800 季，`stop_reason=year_limit`，pack v0.5，elapsed 143.1s，`config_hash=2006d418…`）：实际总产出 343.3→**38,403** 亿元/季（×111.8，年均 2.39%）；16+ 人均年产出 1,669→79,017；劳动份额 **52.41%–59.46%**（年均 58.34%，末期 59.46%）；失业率 **4.38%–8.96%**（峰值 1926Q1 8.96%，1940Q1 低点 4.38%，末期 5.13%，年均 4.83%）；政府赤字/GDP 绝对值 ≤0.81%；政府债务/GDP −14.5%～+19.8%；家庭债务 1928Q1 金额峰值 133.0 亿元（比率峰值 32.7% 在 1927Q3）→1933Q4 归零；家庭金融资产 0→127,432 亿元（**3.32×季度 GDP ≈0.83×年化 GDP**）；资源剩余 ≥88.9%；农业占比 50.0%→15.6%、工业 20.0%→25.0%、服务业 30.0%→59.4%；末期 C/G/I 50.8%/13.3%/35.8%（`G_plan` 13.9%，配给残差显著缩小）；超额需求缺口最大 3.2%（期末 2.5%）；`plausibility_gates` **8/8**、`stylized_facts` **7/7** 全部通过。**披露**：残差配给仍产生强制储蓄（期末约 1.3%–1.5% 季度 GDP），在 4%/年财富动用下家庭资产存量主要由其维持。M2.7（pack v0.4，343.3→38,044、劳动份额 52.4–59.71%、家庭债务 1929Q3 峰值 224.8 亿元→1934Q4 归零）见 `docs/m27_household_debt.md`；M2.6 见 `docs/m26_secondary_audit.md`；原 M2 病态轨迹作为反例保留在 `docs/ussr_1922_long_run.md` / `docs/m25_realism_audit.md`。
- 说明：M2.8/M2.7/M2.6/M2.5 为单国、固定相对价格（`p≡1`）实际量模型，不模拟多国世界体系/外贸/汇率/货币通胀；“世界环境”体现为 1922 年苏联的初始结构、技术/资本条件与 NEP 混合经济占位（净出口设 0 作封闭近似）。M2.6 增加 Engel 一致需求结构、政府支出构成先验与工资目标对齐；M2.7 增加家庭债务存量/信贷约束；M2.8 补全家庭金融资产端、储蓄倾向随发展过渡与生命周期财富效应，并把投资改为消费/政府后的剩余，把统一配给缺口从 ~24%（M2.7 审查探针；v0.4 归档未含 xi）降至 ~2%–3%（残差仍产生约 1.3%–1.5% 季度 GDP 的强制储蓄，已披露）；历史包为粗颗粒锚点，不是官方统计重建，也不以复现现实苏联历史为目标。数值复现依赖脚本默认的单线程 BLAS 设置（脚本在 import numpy 前设 `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1`）；多线程 BLAS 可造成末位差异累积（曾观测 Y_final 38,463 vs 归档 38,403、门禁仍 8/8），`config_hash` 不含线程数。200 年宽范围 104 路径集合（seeds 100–203，8+32+64；104/104）与 4 个区间端点角点探针（4/4）也全部通过宽门禁（见 `docs/m28_household_assets.md` §3），但门禁阈值较宽，不等于对极端路径的预测可靠。

## 场景卡（M1 支持范围）

```yaml
name: "slice: +5pp gov spending"
pack: mini_slice
seed: 42
horizon: { start_year: 2025, years: 2 }     # 1–200 年；>20 年告警（200 年仅长程历史推演）
cards:
  - type: policy.gov_spending
    delta_gdp_share: 0.05                   # [-0.1, 0.1]，占潜在产出
    start_year: 2025                         # 半开区间 [start, start+years)
    implementation:                          # 可选：执行约束
      realization_rate: 0.5                  # [0,1] 实际执行率（η^impl；默认 1）
      lag_quarters: 2                        # [0,8] 延迟季度（默认 0）
```

- 同字段多卡：按出现顺序**后者覆盖前者**（last-wins）；M2 引擎按卡片的 `implementation.lag_quarters` 做季度级激活。
- CLI 退出码：`0` 成功；`2` 校验失败（坏 YAML / schema / 未知参数 / 越界等，一次列全）；`3` 运行期不变式失败（`InvariantViolation`）；`4` 内部错误。
- 引擎：`--engine slice`（默认 M1 切片，仅实现 `policy.gov_spending`）；`--engine meso`（M2 中观内核，实现全部 15 类卡片、融资固定点与 earmark；若 pack 带 `data.realism`（如 `ussr_1922` v0.5），`run_meso` 自动分派到 M2.5 现实主义层并返回 `engine=meso_realism`）。`validate --engine meso` 校验 M2 场景。`packs/china_coarse/pack.yaml` 为锚点包 v0.2（含 M2 data 块，非官方校准；正式标定见 M4 路线）。

## 目录结构

```
packs/
  mini_slice/pack.yaml              # M1 切片参数包（3 行业 × 6 职业组，示意数值）
  china_coarse/pack.yaml            # 中国粗颗粒参数包 v0.2（10 行业 × 12 职业组，含 M2 data 块；锚点见 SOURCES.md）
  china_coarse/SOURCES.md           # 来源 / 推导 / 限制
  china_coarse/history/2024_base.yaml # 2024 基期锚点观测（calibration）+ 失业率 holdout（active，M1 自动降级 pending_model）
  china_coarse/fixtures/*.yaml      # M0 数据可行性工具 fixtures（示意数据，非官方）
  ussr_1922/pack.yaml               # 1922 年苏联建国环境包（10×12；Maddison/C 级历史占位）
  ussr_1922/SOURCES.md              # 来源 / 推导 / 限制
  ussr_1922/history/1922_base.yaml  # 1922 基期锚点观测
scenarios/examples/*.yaml           # 示例场景（切片 3 个 + 中国包 4 个 + 苏联 1 个）
scripts/build_china_pack.py         # 中国粗颗粒包建包脚本（IPF / 工资 / 暴露度 / 资本 / M2 数据）
scripts/build_ussr_pack.py          # 1922 苏联建国环境包建包脚本（M2.5 二元经济 + M2.6 结构需求/工资目标 + M2.7 家庭债务 + M2.8 家庭资产/储蓄率）
scripts/run_ussr_1922.py            # 1922 苏联 200 年独立推演（M2.8–M2.5 现实主义层；无 1922 后历史输入）
scripts/sensitivity_ussr_1922.py    # 关键先验的方向性敏感性检查（默认 40 年；支持 --years 200 --out-dir）
scripts/ensemble_ussr_1922.py       # 种子化 8 路径 × 60 年集合（TFP/投资冲击 + 参数抽样；周期/回撤/门禁）
scripts/analyze_ussr_1922.py        # 200 年轨迹的一般社会科学规律一致性检查（Okun/工资—生产率等）
scripts/corner_probe_ussr_1922.py   # 4 个区间端点角点的 200 年探针（M2.8；输出 runs/ussr_1922_corner_probe/summary.json）
scripts/propose_with_llm.py         # LLM 提案生成器 CLI（OpenAI-compatible；不进入运行回路）
src/socsim/
  schema.py                         # 四类参数 registry / 15 类卡片 / PackData（含 M2/IO/所有权）
  pack.py                           # 加载 / 校验 / 频率换算 / 引擎相关卡片校验
  cells.py                          # Grid / CalibratedBase / 基期闭式校准
  mechanisms/production.py          # 归一化 CES / ad / TFP / Y^act / 切片配给(规则 R) / evaluate_meso
  mechanisms/demand.py              # 切片需求（C 残差 / NX / G / gov_spending 卡）
  mechanisms/cost.py                # M2 短期/长期联合成本最小化求解器（SLSQP，多初值）
  accounting.py                     # I3 / I4 / I10 / I12 断言（相对残差 1e-8）
  runner.py                         # 切片 runner（确定性 / config_hash / 序列记录）
  meso.py                           # M2 中观内核（技术/生产/规则 R/劳动/价格/财政/分位/融资/消融）
  realism.py                        # M2.5–M2.8 现实主义层（二元经济/工资—分配冲突/劳动摩擦/投资财政/资源人口/家庭债务与金融资产/门禁）
  meso_policy.py                    # M2 全部 15 类卡片 → 逐季参数路径解析
  ablation.py                       # 消融钩子（替代/互补）与 M2 6 通道消融 + Shapley
  replay.py                         # 历史观测契约 / 回放比对 / 指标 extractor
  proposal.py                       # 模型提案 schema / 受校验入口（不执行）
  llm_proposal.py                   # LLM 提案 prompt/调用/解析（OpenAI-compatible）
  theory_v02.py                     # 理论 v0.2 劳动价值/剩余价值率/阶级所有权账
  datafeas.py                       # IPF / 十等分拟合 / 暴露度覆盖率 / 验收阈值
  report/                           # build.py + template.html.j2（自包含离线 HTML）
  cli.py                            # socsim validate / run / replay / proposal
tests/                              # 188 个测试（pytest；含 test_realism.py / 更新后的 test_ussr_pack.py）
docs/
  superpowers/specs/2026-12-21-social-simulator-design.md   # 设计文档 v0.4.2
  superpowers/plans/2026-12-21-socsim-m0-m1-foundation.md   # M0+M1 实施计划（14 任务）
  data_inventory.md                 # M0 数据清单（来源 / 年份 / 状态 / 等级）
  m1_gate.md                        # M1 门禁记录与性能实测
  m2_gate.md                        # M2 门禁记录与性能实测
  m25_realism_audit.md              # M2→M2.5 反社会规律审计、修复设计、200 年结果与限制
  m26_secondary_audit.md            # M2.6 第二轮审计：劳动份额目标稀释、Engel/结构转型反转、工资-led 稳定化
  m27_household_debt.md             # M2.7 家庭债务存量与信贷约束（v0.4）
  m28_household_assets.md           # M2.8 家庭金融资产/储蓄率过渡/投资余额闭合（v0.5）
  ussr_1922_long_run.md             # 1922 苏联环境 200 年独立推演记录（M2.8；含原 M2 反例对照）
```

## 文档

- **设计文档 v0.4.2**（经 5 轮 12 份独立审查修订）：[`docs/superpowers/specs/2026-12-21-social-simulator-design.md`](docs/superpowers/specs/2026-12-21-social-simulator-design.md)
  - 核心约定：全实际量模型（无名义量/货币/通胀）；恒等式相对残差 <1e-8；独立消融反事实 + 显式交互项；校准 = 闭式基期成本份额；参数四类 registry；先验带与“先验内稳定性”而非点预测。
- **M0+M1 实施计划**：[`docs/superpowers/plans/2026-12-21-socsim-m0-m1-foundation.md`](docs/superpowers/plans/2026-12-21-socsim-m0-m1-foundation.md)
- **M1 门禁记录**：[`docs/m1_gate.md`](docs/m1_gate.md)
- **M2 门禁记录**：[`docs/m2_gate.md`](docs/m2_gate.md)
- **M2.5 现实主义审计**：[`docs/m25_realism_audit.md`](docs/m25_realism_audit.md)
- **M2.6 第二轮审计（工资目标 + Engel/结构转型）**：[`docs/m26_secondary_audit.md`](docs/m26_secondary_audit.md)
- **M2.7 家庭债务存量与信贷约束**：[`docs/m27_household_debt.md`](docs/m27_household_debt.md)
- **M2.8 家庭金融资产/储蓄率过渡/投资余额闭合**：[`docs/m28_household_assets.md`](docs/m28_household_assets.md)
- **1922 苏联 200 年独立推演**：[`docs/ussr_1922_long_run.md`](docs/ussr_1922_long_run.md)

## 已知边界与模型约定（M2 / M2.5 / M2.6 / M2.7 / M2.8 阶段）

- **参考模型**：全实际量（无名义量/货币/通胀/金融）；无中间投入 IO 最终需求联动、无贸易/汇率/全球价值链；M2 参考内核无家庭资产负债表，M2.7/M2.8 现实主义层已增家庭债务/金融资产存量、储蓄率过渡与财富动用；无迁移/老龄化内生、无企业异质性；微观采样人口层属 M3，LHS/MC/PRCC 属 M5。这些是模型边界与后验扩展方向。
- **M1 切片**：固定 `p≡1`、固定工资/就业/资本；仅 `policy.gov_spending`。**M2 引擎**：动态价格/工资/就业/资本/财政/分位账本，全部 15 类卡片、融资固定点与 earmark、6 通道消融与 Shapley。**M2.5 现实主义层**（`data.realism` 启用，如 `ussr_1922`）：二元经济/小农家庭、工资—生产率—分配冲突（含城市化/产业后备军内生目标）、劳动市场摩擦/自然失业/劳动囤积、有限农村吸收、投资/财政稳定器、技术人口资源约束、AI 因子禁用、固定相对价格；单国、无货币/金融/开放世界（开放经济为可选默认关闭模块），参数为 C 级一般先验；realism 模式下 `policy.financing` / `policy.retraining` / `policy.robot_tax` 与全部 4 类 `tech.*` 卡（`ai_progress`/`exposure`/`new_tasks`/`complementarity`）未接线语义并由 `validate` 明确拒绝（其余政策卡可用）；详见 `docs/m25_realism_audit.md`。**M2.6 第二轮细化**：工资目标按 `share_target/base_labor_share` 对齐（离散平滑下终值接近目标，约差 0.6pp）、Engel 一致 LES 边际预算份额与政府支出构成先验、产业后备军系数 0.30→0.10 抑制工资-led 高失业正反馈；详见 `docs/m26_secondary_audit.md`。**M2.7**：家庭债务存量/信贷约束与利润—投资渠道（Kalecki/Goodwin）；详见 `docs/m27_household_debt.md`。**M2.8**：家庭金融资产/储蓄率过渡（4%/年）/4% 财富动用/投资余额闭合（残差 ~2–3% 就业—产能缺口仍产生强制储蓄）/利润—投资敏感度 1.2；长期结构平台（农业约 15.6%、服务约 59%）、投资率约 35.8% 与政府净金融资产为闭合/先验渐近结果，不是对高收入经济体的预测，详见 `docs/m28_household_assets.md` §4。
- **回放**：`socsim replay` 支持 slice/meso 两引擎、年度/季度期间对齐、calibration/holdout 分离；`active` 指标在缺少对应序列时降级为 `pending_model`。中国 2024 回放 calibration 14 条均比较（平均相对误差 ~0.17%），2024 失业率模型 ~5.14% vs 观测 5.1%。
- **理论承诺**：`theory_commitment` + `value_choice` 标签 + `h_base` 劳动时间账；M2 另输出 theory v0.2 劳动价值 `(I−A^T)^{-1}l`、必要/剩余劳动时间、剥削率代理、资本收入按国有/私营/外资归属性拆分；`io.A/ownership` 为 C 级占位先验，**不是官方投入产出表或所有权统计**；`capital_share=GOS/Y` 不是剥削率。
- **模型数值**：M2 的 `deciles/demography/skill_distance/markup/industry_growth/io/ownership` 与多数固定标量为 C 级占位/先验；M2 基期闭合用内部税收标化倍率与有效储蓄率使 `Def0=0` 且 LES 消费=C0（不改变 pack 原始锚点记录）；`g^w/s_bar/ret/nx_share/pen_t` 为价值/标定选择（`value_choice`）。
- **提案与 LLM**：`socsim proposal validate` 只校验提案 schema 与目标 registry，不执行、不合并；`scripts/propose_with_llm.py` 通过环境变量调用 OpenAI-compatible 接口并强制走同一校验，LLM 不进入运行/核算回路。
- **性能**：M2 中性 mini 60 季实测约 56 ms（`tests/test_meso_stability.py` 打印）；含政策冲击/中国 10×12 联合成本求解的耗时随求解次数增加，实测记录在测试与 CI 输出中。切片 60 季约 11 ms。M2.8/M2.7/M2.6/M2.5 苏联 200 年（800 季、10×12 网格、鲁棒 SLSQP 热启动）实测约 2.6–3.2 分钟（最终 M2.8 143.1 秒、M2.7 186.2 秒）；`runs/ussr_1922_200y_realism/` 记录最终轨迹与门禁。
- 切片/占位数值与 fixtures 均为**示意**（非官方数据）；`docs/data_inventory.md` 记录官方来源与状态；`h_base` 为中国包 44h/周 / mini_slice 40h/周，属 C 级测量选择先验。

## 路线图（已完成 M2 + M2.5 + M2.6 + M2.7 + M2.8；后续里程碑）

- **已完成**：M0（脚手架/数据可行性）、M1（垂直切片）、M1.5（证据与语义层）、M2（中观内核：长短期联合成本最小化、完整劳动市场/再培训、全部 15 类卡与融资固定点/earmark、6 通道消融+Shapley、稳定性/性能门禁、理论 v0.2、LLM 提案生成器）、M2.5（现实主义层：二元经济/小农家庭、工资—生产率—分配冲突、劳动摩擦/劳动囤积、投资/财政稳定器、技术—人口—资源约束、合理性门禁；1922 苏联 200 年独立推演）、M2.6（第二轮细化：劳动份额目标对齐、Engel 一致需求结构、政府支出构成先验、产业后备军系数修正；v0.3 重跑、敏感性 8/8 与集合 8/8）、M2.7（家庭债务存量/信贷约束；v0.4 重跑、敏感性 8/8、集合 8/8 与宽范围 32/32）、M2.8（家庭金融资产/储蓄倾向过渡/生命周期财富效应 + 投资余额闭合（残差仍含强制储蓄）；v0.5 重跑、门禁 8/8 与 stylized 7/7）。
- **M3 微观配额采样层**：先 1 后余数配额、层内 raking 权重、整数事件、空层补充与重定龄、末位保护、固定 N、抽样噪声、I9 门禁。
- **M4 参数包与校准**：`china_coarse` 正式填数、`g^w` 与中心值标定、留出对照、反演一致性/唯一性、体检。
- **M5 不确定性、稳定性与追踪**：LHS/MC（meso-only, 400）、PRCC+bootstrap、结构网格、方向测试、依赖追踪、MC 预算硬门禁。
- **M6 场景 DSL 完整 + 示例**：`counterfactuals`、`uncertainty: keep` / `monte_carlo` / `scope` 等 DSL 全集、更多示例。
- **M7 报告、CLI 与收尾**：0–9 节完整报告、数据字典、局限卡、数据绑定/离线/交互测试、端到端回归。

## 开发约定

- 依赖：`pydantic>=2.7, numpy>=1.26, scipy>=1.11, polars>=0.20, PyYAML>=6.0, Jinja2>=3.1`；dev `pytest>=8.0`（见 `pyproject.toml` / `uv.lock`）。
- 全实际量（基期不变价、相对价格归一）；恒等式每季断言相对残差 <1e-8；机制内数值求解容差 1e-11；同 `(scenario, seed)` 逐位一致。
- 报告离线：`report.html` 单文件、内嵌 JSON 数据、无任何 `http(s)` 外链；场景名等进入 JSON/HTML 前均转义。

## License

[MIT](LICENSE) © 2026 Hab1nA
