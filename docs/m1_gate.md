# M1 垂直切片门禁记录

- 日期：2026-12-21
- 复现：`uv run pytest -v`；`uv run socsim validate scenarios/examples/01_slice_gov_spending.yaml`；`uv run socsim run scenarios/examples/01_slice_gov_spending.yaml -o runs/slice_demo`

| 门禁项 | 结果 | 证据 |
|---|---|---|
| 恒等式 I3/I4/I10/I12 每季 <1e-8 | 通过 | `tests/test_slice_runner.py::test_baseline_all_identities_and_t0_exact` |
| 基期闭式校准 & KKT（<1e-5） | 通过 | `tests/test_calibration.py`、`tests/test_production.py::test_base_kkt_conditions_hold` |
| 配给/规则 R（切片） | 通过 | `tests/test_rationing_R.py`、`tests/test_slice_runner.py::test_positive_card_triggers_rationing` |
| 1 张政策卡（policy.gov_spending） | 通过 | `tests/test_pack_validate.py`、`tests/test_slice_runner.py` |
| 消融钩子（通道 1 替代） | 通过 | `tests/test_ablation.py` |
| 最小报告数据绑定/离线 | 通过 | `tests/test_report.py` |
| 性能实测（60 季） | 11.17 ms | `tests/test_perf_slice.py` 输出 |
| 数据可行性 spike（IPF / 十等分 / 暴露度） | 通过 | `tests/test_datafeas.py` |

## 复现结果摘要

- `uv run pytest -q`：退出码 0，55 项全部通过（`pyproject.toml` 已含 `addopts = "-q"`，故 `-q` 叠加后不打印汇总行；`uv run pytest -v` 显示 `55 passed in 2.37s`）
- 性能实测输出：`[perf] slice 60 quarters: 11.17 ms`（全量测试运行中捕获；单独运行一次为 27.62 ms，均远低于 5.0 s 门禁）
