# M1 垂直切片门禁记录

- 日期：2026-12-21
- 复现：`uv run pytest -v -s`（`[perf]` 行需要 `-s` 才显示）；`uv run socsim validate scenarios/examples/01_slice_gov_spending.yaml`；`uv run socsim run scenarios/examples/01_slice_gov_spending.yaml -o runs/slice_demo`

| 门禁项 | 结果 | 证据 |
|---|---|---|
| 恒等式 I3/I4/I10/I12 每季 <1e-8 | 通过 | `tests/test_slice_runner.py::test_baseline_all_identities_and_t0_exact` |
| 基期闭式校准 & KKT（<1e-5） | 通过 | `tests/test_calibration.py`、`tests/test_production.py::test_base_kkt_conditions_hold` |
| 配给/规则 R（切片） | 通过 | `tests/test_rationing_R.py`、`tests/test_slice_runner.py::test_positive_card_triggers_rationing` |
| 1 张政策卡（policy.gov_spending） | 通过 | `tests/test_pack_validate.py`、`tests/test_slice_runner.py` |
| 消融钩子（通道 1 替代） | 通过 | `tests/test_ablation.py` |
| 最小报告数据绑定/离线 | 通过 | `tests/test_report.py` |
| 最小稳定性（60 季中性基线 + θ 增长有界） | 通过 | `tests/test_perf_slice.py::test_slice_neutral_baseline_stationary` |
| 性能实测（60 季） | 11.07 ms | `tests/test_perf_slice.py` 输出 |
| 数据可行性 spike（IPF / 十等分 / 暴露度） | 通过 | `tests/test_datafeas.py` |

## 复现结果摘要

- `uv run pytest -v -s`：退出码 0，90 项全部通过（`90 passed in 2.64s`）
- 性能实测输出：`[perf] slice 60 quarters: 11.07 ms`（全量测试 `-v -s` 运行中捕获，远低于 5.0 s 门禁）
