# 1922 年苏联环境独立推演归档制品

`runs/` 目录被 `.gitignore` 忽略，为使关键结果可复核，这里归档不可变摘要（JSON/CSV）。

## v0.3_m26（M2.6 第二轮细化，pack v0.3；历史归档，旧阈值/model 标签）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：`scripts/run_ussr_1922.py` 的 200 年（800 季）结果（提交 `4d6acdb` 后、工资 trend exp 修正前的 M2.6 快照；产出 343.3→38,234，劳动份额 52.4–59.25%）。该归档的 `model` 字段沿用当时 `M2.5` 标签，`plausibility_gates` criterion 为旧阈值（u≤0.35、deficit≤0.20、debt≤2.0），只作历史对照，最终结果见 v0.4。
- `ensemble_summary.json`：`scripts/ensemble_ussr_1922.py` 8 路径 × 60 年（8/8 门禁通过）。
- `sensitivity_200y_summary.json`：`scripts/sensitivity_ussr_1922.py --years 200` 8 个变体（8/8 门禁通过）。

## v0.4_m27（M2.7 家庭债务存量 + 利润—投资渠道，pack v0.4）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：最终 200 年结果（`runs/ussr_1922_200y_realism/` 的副本）。
- `ensemble_summary.json`：最终 8 路径 × 60 年集合（8/8 门禁通过；增速 3.98–4.48%、劳动份额 49.2–61.1%、失业峰值 7.06–8.89%、政府债务绝对值 ≤21.07%、家庭债务/GDP ≤76.5%、资源≥94.99%）。
- `ensemble32_summary.json`：扩展 32 种子 × 60 年稳健性集合（32/32 门禁通过；增速 3.65–4.48%、劳动份额 48.9–62.6%、失业峰值 7.06–9.73%、政府债务绝对值 ≤22.11%、家庭债务/GDP ≤80.7%、资源≥94.5%）。
- `ensemble32_wide48_summary.json`：宽范围 32 种子（seeds 100–131；target 0.48–0.65、feedback 0.5–1.0、migration 0.05–0.14、TFP 0.014–0.026、资源 10k–50k；P1 修复后 32/32 通过；增速 3.49–4.68%、劳动份额 47.9–69.3%、失业峰值 6.29–9.51%、债务≤22.76%、家庭债务/GDP≤83.3%、资源≥91.1%、最大回撤 −1.3%～−2.9%）。
- `sensitivity_200y_summary.json`：最终 8 变体 200 年敏感性（8/8 门禁通过；elapsed 1593.6s；增速 2.12–2.54%、劳动份额 50.0–64.6%、失业峰值 6.16–8.09%、政府债务/GDP −22.5%～+20.0%、家庭债务/GDP ≤71.4%、资源剩余 ≥59.5%）。

复现命令（在仓库根目录）：

```bash
uv run python scripts/run_ussr_1922.py --progress-every 80
uv run python scripts/analyze_ussr_1922.py
uv run python scripts/ensemble_ussr_1922.py
uv run python scripts/sensitivity_ussr_1922.py --years 200 --out-dir runs/ussr_1922_sensitivity_200y_v04
```

所有输入只使用 1922 年初始环境与一般社会科学/马克思主义理论先验；不读取 1922 年后历史观测/事件/结果。详见 `docs/ussr_1922_long_run.md`、`docs/m26_secondary_audit.md`、`docs/m27_household_debt.md`。
