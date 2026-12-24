# 1922 年苏联环境独立推演归档制品

`runs/` 目录被 `.gitignore` 忽略，为使关键结果可复核，这里归档不可变摘要（JSON/CSV）。

## v0.3_m26（M2.6 第二轮细化，pack v0.3）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：`scripts/run_ussr_1922.py` 的 200 年（800 季）结果（提交 `4d6acdb` 后、工资 trend exp 修正前的 M2.6 快照；产出 343.3→38,234，劳动份额 52.4–59.25%）。
- `ensemble_summary.json`：`scripts/ensemble_ussr_1922.py` 8 路径 × 60 年（8/8 门禁通过）。
- `sensitivity_200y_summary.json`：`scripts/sensitivity_ussr_1922.py --years 200` 8 个变体（8/8 门禁通过）。

## v0.4_m27（M2.7 家庭债务存量 + 利润—投资渠道，pack v0.4）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：最终 200 年结果（`runs/ussr_1922_200y_realism/` 的副本）。
- `ensemble_summary.json`：最终 8 路径 × 60 年集合（8/8 门禁通过；增速 3.98–4.48%、劳动份额 49.1–61.1%、失业峰值 7.1–9.1%、政府债务绝对值 ≤21.4%、家庭债务/GDP ≤75%、资源≥95.0%）。
- `sensitivity_200y_summary.json`：最终 8 变体 200 年敏感性（运行完成后回填/更新）。

复现命令（在仓库根目录）：

```bash
uv run python scripts/run_ussr_1922.py --progress-every 80
uv run python scripts/analyze_ussr_1922.py
uv run python scripts/ensemble_ussr_1922.py
uv run python scripts/sensitivity_ussr_1922.py --years 200 --out-dir runs/ussr_1922_sensitivity_200y_v04
```

所有输入只使用 1922 年初始环境与一般社会科学/马克思主义理论先验；不读取 1922 年后历史观测/事件/结果。详见 `docs/ussr_1922_long_run.md`、`docs/m26_secondary_audit.md`、`docs/m27_household_debt.md`。
