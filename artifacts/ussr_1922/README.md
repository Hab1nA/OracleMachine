# 1922 年苏联环境独立推演归档制品

`runs/` 目录被 `.gitignore` 忽略，为使关键结果可复核，这里归档不可变摘要（JSON/CSV）。

## v0.5_m28（M2.8 家庭金融资产/储蓄倾向 + 投资余额闭合，pack v0.5）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：最终 200 年结果（`runs/ussr_1922_200y_realism/` 副本；800 季、`stop_reason=year_limit`、elapsed 156.7s、`config_hash=b9c5349b…`、门禁 8/8、stylized 7/7；产出 343.3→38,172、劳动份额 52.41–59.47%、失业 4.39–8.91%、家庭债务峰值 159.3 亿元/38.3%→1937Q4 归零、家庭资产 0→1.85×GDP、政府债务/GDP −14.74%～+19.82%、资源 ≥89.13%、超额需求缺口 ≤3.38%/期末 2.69%）。
- `ensemble_summary.json`：最终 8 路径 × 60 年集合（8/8 门禁通过；elapsed 144.1s；增速 3.82–4.34%、劳动份额 47.1–61.1%、失业峰值 7.59–14.71%、政府债务绝对值 ≤30.51%、家庭债务/GDP ≤60.7%、家庭资产/GDP ≤1.25×、资源≥95.97%、负增长季度 20–37/240、最大回撤 −1.05%～−1.87%）。
- `ensemble32_summary.json`：扩展 32 种子 × 60 年标准集合（seeds 42–73；32/32 门禁通过；elapsed 446.3s；增速 3.43–4.34%、劳动份额 46.7–62.4%、失业峰值 7.59–17.37%、政府债务绝对值 ≤37.05%、家庭债务/GDP ≤63.0%、家庭资产/GDP ≤1.28×、资源≥95.68%）。
- `ensemble100_summary.json`：100 种子 × 60 年标准集合（seeds 42–141；100/100 门禁通过；elapsed 517.0s；增速 3.38–4.34%、劳动份额 46.7–62.9%、失业峰值 7.42–17.37%、政府债务绝对值 ≤37.05%、家庭债务/GDP ≤63.0%、家庭资产/GDP ≤1.28×、资源≥95.36%、最大回撤 −1.05%～−3.44%）。
- `ensemble200y_summary.json`：200 年随机集合（8 路径，seeds 42–49；8/8 门禁通过；elapsed 231.1s；增速 2.31–2.48%、劳动份额 46.3–62.5%、失业峰值 7.89–17.28%、政府债务绝对值 ≤37.29%、家庭债务/GDP ≤60.2%、家庭资产/GDP ≤1.96×、资源≥76.6%、最大回撤 −4.0%～−29.6%）。
- `ensemble32_wide48_summary.json`：宽范围边界探针（seeds 100–131；target 0.48–0.65、feedback 0.5–1.0、migration 0.05–0.14、TFP 0.014–0.026、资源 10k–50k；**31/32 门禁通过**，seed 107（target 0.4894/feedback 0.638）低目标+低反馈角失业 33.9% 被 `unemployment_bounded` 拒绝；据此 schema 下界由 0.48 收紧为 0.50）。
- `ensemble32_wide50_summary.json`：宽范围 32 种子（schema 合法范围 target 0.50–0.65；其余同；**32/32 门禁通过**；elapsed 160.6s；增速 3.11–4.44%、劳动份额 48.0–69.6%、失业峰值 6.87–14.28%、政府债务绝对值 ≤30.89%、家庭债务/GDP ≤56.3%、家庭资产/GDP ≤1.37×、资源≥92.99%、最大回撤 −1.39%～−2.98%）。
- `sensitivity_200y_summary.json`：200 年敏感性 8 变体（8/8 门禁通过；elapsed 501.5s；baseline 与主轨迹一致；增速 2.09–2.58%、劳动份额 49.17–64.32%、失业峰值 7.08–11.68%、政府债务/GDP −15.9%～+25.0%、家庭债务/GDP ≤53.7%、资源剩余 ≥67.9%）。
- `sensitivity_m28_params_summary.json`：M2.8 新参数 6 变体（saving_target 0.005/0.02、transition 20 年、wealth_draw 0、asset_interest 0、erosion 0.04；6/6 门禁通过；elapsed 379.8s；增速 2.39–2.40%、失业峰值 8.30–9.02%、家庭债务/GDP 峰值 ≤65.8%、资源剩余 ≥88.72%）。
- `policy_cards_smoke_summary.json`：40 年政策卡烟雾测试（income_tax×1.1、gov_spending+2pp、consumption_tax+5pp、minimum_wage 年增 2%；4/4 门禁通过；elapsed 16.7s；增速 4.01–4.02%、失业峰值 8.91–9.99%）。

复现命令（在仓库根目录）：

```bash
uv run python scripts/run_ussr_1922.py --progress-every 80
uv run python scripts/analyze_ussr_1922.py
uv run python scripts/ensemble_ussr_1922.py --seeds 42-49 --years 60 --jobs 4 --out-dir runs/ussr_1922_ensemble
uv run python scripts/ensemble_ussr_1922.py --seeds 42-73 --years 60 --jobs 4 --out-dir runs/ussr_1922_ensemble_32
uv run python scripts/ensemble_ussr_1922.py --seeds 100-131 --years 60 --jobs 4 \
  --target-range 0.50,0.65 --tfp-range 0.014,0.026 --migration-range 0.05,0.14 \
  --feedback-range 0.5,1.0 --resource-range 10000,50000 \
  --out-dir runs/ussr_1922_ensemble_32_wide50
uv run python scripts/sensitivity_ussr_1922.py --years 200 --jobs 4 --out-dir runs/ussr_1922_sensitivity_200y_v05
```

## v0.4_m27（M2.7 家庭债务存量 + 利润—投资渠道，pack v0.4；历史归档）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：M2.7 最终 200 年结果（产出 343.3→38,044、劳动份额 52.41–59.71%、家庭债务 1929Q3 峰值 224.8 亿元 / 1928Q4 比率峰值 51.3%→1934Q4 归零）。
- `ensemble_summary.json`：8 路径 × 60 年（8/8；增速 3.98–4.48%、劳动份额 49.2–61.1%、失业峰值 7.06–8.89%、债务≤21.07%、家庭债务/GDP≤76.5%、资源≥94.99%）。
- `ensemble32_summary.json`：32 种子 × 60 年（32/32；增速 3.65–4.48%、劳动份额 48.9–62.6%、失业峰值 7.06–9.73%、债务≤22.11%、家庭债务/GDP≤80.7%、资源≥94.5%）。
- `ensemble32_wide48_summary.json`：宽范围 32 种子（seeds 100–131；32/32；增速 3.49–4.68%、劳动份额 47.9–69.3%、失业峰值 6.29–9.51%、债务≤22.76%、家庭债务/GDP≤83.3%、资源≥91.1%、最大回撤 −1.3%～−2.9%）。
- `sensitivity_200y_summary.json`：8 变体 200 年敏感性（8/8 门禁通过；elapsed 1593.6s；增速 2.12–2.54%、劳动份额 50.0–64.6%、失业峰值 6.16–8.09%、政府债务/GDP −22.5%～+20.0%、家庭债务/GDP ≤71.4%、资源剩余 ≥59.5%）。
- `pre_profit_200y_summary.json`：关闭利润—投资渠道对照（可复现：`uv run python scripts/run_ussr_pre_profit.py`；`config_hash=bba368ed…`；产出 38,572、家庭债务峰值/GDP 59.4%、门禁通过）。

## v0.3_m26（M2.6 第二轮细化，pack v0.3；历史归档，旧阈值/model 标签）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：`scripts/run_ussr_1922.py` 的 200 年（800 季）结果（提交 `4d6acdb` 后、工资 trend exp 修正前的 M2.6 快照；产出 343.3→38,234，劳动份额 52.4–59.25%）。该归档的 `model` 字段沿用当时 `M2.5` 标签，`plausibility_gates` criterion 为旧阈值（u≤0.35、deficit≤0.20、debt≤2.0），只作历史对照。
- `ensemble_summary.json`：`scripts/ensemble_ussr_1922.py` 8 路径 × 60 年（8/8 门禁通过）。
- `sensitivity_200y_summary.json`：`scripts/sensitivity_ussr_1922.py --years 200` 8 个变体（8/8 门禁通过）。

所有输入只使用 1922 年初始环境与一般社会科学/马克思主义理论先验；不读取 1922 年后历史观测/事件/结果。详见 `docs/ussr_1922_long_run.md`、`docs/m28_household_assets.md`、`docs/m27_household_debt.md`、`docs/m26_secondary_audit.md`、`docs/m25_realism_audit.md`。
