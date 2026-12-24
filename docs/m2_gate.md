# M2 中观内核门禁记录

- 日期：2026-12-24
- 复现：`uv run pytest -q`（全量 170 passed）
- 定位：M2 中观内核（全网格 10×12）；M1 切片 `run_slice` 保留为兼容路径；默认引擎为 slice，`--engine meso` 运行 M2。

| 门禁项 | 结果 | 证据 |
|---|---|---|
| M2 数据块与固定标量 registry（schema_version=2） | 通过 | `tests/test_m2_pack.py`（两包形状/份额/列和/LES 基期复现/v1 兼容/坏值拒绝） |
| 短跑联合成本最小化（基期多初值、KKT 近似） | 通过 | `tests/test_meso.py::test_cost_solver_base_multistart`（基期 L≈L0 相对差 <1e-4） |
| 长期联合成本最小化 `K*` | 通过 | `tests/test_meso.py::test_long_run_solver_recovers_base`（K^C*/K^A*≈K0 相对误差 <1e-4） |
| 技术块（θ/q_A/α(t)/g_i/κ_i/ν_i/x_t）与生产/规则 R | 通过 | `tests/test_meso.py::test_evaluate_meso_base_and_dynamic_terms`、`run_meso` 每季 I1–I8/I10/I12–I14（I9/I11 不适用）断言 |
| 全部 15 类场景卡（M2 引擎） | 通过 | `tests/test_meso.py::test_all_card_types_run_in_meso`（参数化 14 卡 + gov_spending）、`test_meso_validation_engine_and_theory_v02` |
| 整季融资固定点 tax/cut/mixed + earmark | 通过 | `tests/test_meso.py::test_financing_modes_hit_no_card_target`（四模式赤字率匹配无卡基准，容差 2e-4） |
| 6 通道消融 + Shapley | 通过 | `tests/test_meso.py::test_meso_ablation_and_shapley_identity`（`I=T−ΣA_k`，`Σφ=−V`） |
| I1–I8、I10、I12–I14（I9 微观层与 I11 跨运行消融不适用）与中性基线稳定性（60 季） | 通过 | `tests/test_meso_stability.py::test_neutral_baseline_stationary_60q`（Y 后 40 季相对变化 <1e-5；u=1；失业率 0.053；Def/Y=0；p=1） |
| 永久性冲击有界 | 通过 | `tests/test_meso_stability.py::test_meso_permanent_shocks_bounded`（q_A↓、G↓、tax↑ 三类） |
| 性能（中性 mini 60 季） | 实测 ~56 ms（远低于 100 ms 目标） | `[perf] meso mini 60q` 输出 |
| 历史回放（M2 动态） | 通过 | `tests/test_meso.py::test_meso_china_2024_replay_compares_unemployment`；calibration 14 条平均相对误差 ~0.17%，2024 失业率模型 ~5.14% vs 观测 5.1% |
| 理论 v0.2 劳动价值/剩余价值率/阶级所有权账 | 通过 | `tests/test_meso.py::test_meso_validation_engine_and_theory_v02`；报告含“理论 v0.2”节 |
| LLM 提案生成器（外部接口 + 校验入口） | 通过 | `tests/test_llm_proposal.py`（18 passed，不联网 mock） |

## 已知模型约定

- M2 数据块（`io/ownership/deciles/demography/skill_distance` 等）为 C 级占位/先验，非官方校准；正式填数与标定属 M4。
- 基期闭合使用内部直接税标化倍率与有效储蓄率（不修改 pack 原始锚点）；`value_choice` 参数在报告假设面板可见。
- 全实际量模型；微观采样层（M3）、LHS/MC/PRCC（M5）、报告全集（M7）按设计路线独立演进。
