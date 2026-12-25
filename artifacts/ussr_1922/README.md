# 1922 年苏联环境独立推演归档制品

`runs/` 目录被 `.gitignore` 忽略，为使关键结果可复核，这里归档不可变摘要（JSON/CSV）。

## v0.5_m28（M2.8 家庭金融资产/储蓄倾向 + 投资余额闭合，pack v0.5）

- `summary.json`、`stylized_facts.json`、`trajectory.csv`：最终 200 年结果（`runs/ussr_1922_200y_realism/` 副本；800 季、`stop_reason=year_limit`、elapsed 143.1s、`config_hash=2006d418…`、门禁 8/8、stylized 7/7；产出 343.3→38,403、劳动份额 52.41–59.46%、失业 4.38–8.96%、家庭债务峰值 133.0 亿元/32.7%→1933Q4 归零、家庭资产 0→3.32×季度 GDP（≈0.83×年化）、政府债务/GDP −14.47%～+19.82%、资源 ≥88.9%、超额需求缺口 ≤3.17%/期末 2.47%；`trajectory.csv` 另含 `interest_a_total`、`erosion_h_total`、`S_h_total`、`Ydisp_total`、`excess_demand_gap`、`xi_mean`、`G_plan_share`）。
- `ensemble_summary.json`：最终 8 路径 × 60 年集合（seeds 42–49；8/8 门禁通过；elapsed 143.4s；增速 3.88–4.40%、劳动份额 47.9–61.1%、失业峰值 7.62–11.40%、政府债务绝对值 ≤23.51%、家庭债务/GDP ≤43.73%、家庭资产/GDP ≤2.27×季度、缺口峰值 ≤4.24%、资源≥95.80%、最大回撤 −1.11%～−1.88%）。
- `ensemble32_summary.json`：扩展 32 种子 × 60 年标准集合（seeds 42–73；32/32 门禁通过；elapsed 450.0s；增速 3.49–4.40%、劳动份额 47.8–62.5%、失业峰值 7.62–13.68%、政府债务绝对值 ≤27.98%、家庭债务/GDP ≤44.07%、家庭资产/GDP ≤2.35×季度、缺口峰值 ≤4.71%、资源≥95.55%、最大回撤 −1.11%～−3.45%）。
- `ensemble32_wide50_summary.json`：宽范围 32 种子（schema 合法范围 target 0.50–0.65、feedback 0.5–1.0、migration 0.05–0.14、TFP 0.014–0.026、资源 10k–50k；seeds 100–131；**32/32 门禁通过**；elapsed 437.4s；增速 3.17–4.50%、劳动份额 48.4–69.5%、失业峰值 7.03–12.73%、政府债务绝对值 ≤26.21%、家庭债务/GDP ≤43.8%、家庭资产/GDP ≤2.52×季度、缺口 ≤4.87%、资源≥92.75%、最大回撤 −1.39%～−2.99%）。
- `ensemble100_summary.json`：100 种子 × 60 年标准集合（seeds 42–141；100/100 门禁通过；elapsed 602.6s；增速 3.44–4.40%、劳动份额 47.8–62.9%、失业峰值 7.44–13.68%、政府债务绝对值 ≤27.98%、家庭债务/GDP ≤45.51%、家庭资产/GDP ≤2.35×季度、缺口 ≤4.74%、资源≥95.20%、最大回撤 −1.11%～−3.45%）。
- `ensemble200y_summary.json`：200 年随机集合（8 路径，seeds 42–49；8/8 门禁通过；elapsed 535.5s；增速 2.29–2.48%、劳动份额 47.5–62.4%、失业峰值 8.55–13.70%、政府债务绝对值 ≤33.65%、家庭债务/GDP ≤44.94%、家庭资产/GDP ≤4.14×季度、缺口 ≤6.39%、资源≥76.1%、最大回撤 −4.3%～−32.2%）。
- `sensitivity_200y_summary.json`：200 年敏感性 8 变体（8/8 门禁通过；elapsed 524.4s；baseline 与主轨迹一致；增速 2.09–2.59%、劳动份额 49.68–64.32%、失业峰值 7.09–9.88%、政府债务/GDP −15.5%～+21.4%、家庭债务/GDP ≤40.42%、家庭资产/GDP 峰值 ≤4.16×季度、缺口峰值 ≤8.78%、资源剩余 ≥67.22%）。
- `sensitivity_m28_params_summary.json`：M2.8 新参数 6 变体（saving_target 0.02/0.06 即 2%/6%年、transition 20 年、wealth_draw 0、asset_interest 0、erosion 0.04；6/6 门禁通过；elapsed 521.2s；增速 2.35–2.39%、失业峰值 8.19–9.21%、家庭资产/GDP 峰值 ≤11.62×季度（wealth_draw_none）、缺口峰值 ≤3.77%、资源剩余 ≥88.20%）。
- `policy_cards_smoke_summary.json`：40 年政策卡烟雾测试（income_tax×1.1、gov_spending+2pp、consumption_tax+5pp、minimum_wage 年增 2%；4/4 门禁通过；elapsed 83.8s；增速 4.09–4.11%、失业峰值 8.96–9.92%）。
- `ensemble200y_b_summary.json`：补充 200 年随机集合（seeds 50–57；8/8 门禁通过；elapsed 248.6s；增速 2.29–2.49%、劳动份额 48.7–63.6%、失业峰值 7.67–9.86%、政府债务绝对值 ≤21.27%、家庭债务/GDP ≤41.2%、家庭资产/GDP ≤3.54×季度、资源≥75.3%、最大回撤 −3.5%～−6.5%）；与 seeds 42–49 合并 16 条 200 年路径全部通过。
- `ensemble200y_c_summary.json`：补充 200 年随机集合（seeds 58–73，16 路径；16/16 门禁通过；elapsed 364.5s；增速 2.25–2.49%、劳动份额 48.2–63.6%、失业峰值 7.94–11.79%、政府债务绝对值 ≤24.82%、家庭债务/GDP ≤42.54%、家庭资产/GDP ≤3.73×季度、缺口 ≤5.39%、资源≥76.9%、最大回撤 −3.4%～−25.7%）；与 seeds 42–57 合计 32 条 200 年路径全部通过。
- `pre_profit_v05_summary.json`：当前 v0.5 关闭利润—投资渠道对照（`config_hash=c0acc91c…`；elapsed 242.1s；Y_final 38,704、失业峰值 12.15%、家庭债务/GDP 43.5%、门禁通过）。
- `ensemble200y_wide50_summary.json`：宽范围 200 年 8 路径压力集合（schema 合法范围 target 0.50–0.65、feedback 0.5–1.0、migration 0.05–0.14、TFP 0.014–0.026、资源 10k–50k；seeds 100–107；**8/8 门禁通过**；elapsed 221.3s；增速 2.36%–2.52%、劳动份额 49.0%–68.4%、失业峰值 8.08%–11.27%、政府债务绝对值 ≤24.18%、家庭债务/GDP ≤40.1%、家庭资产/GDP ≤4.24×季度、缺口峰值 ≤9.21%（seed 102）、资源剩余 ≥68.1%、最大回撤 −3.5%～−5.9%）。
- `ensemble200y_wide50_ext_summary.json`：宽范围 200 年扩展集合（seeds 108–139，32 路径；**32/32 门禁通过**；elapsed 1,030.9s；增速 2.09%–2.52%、劳动份额 49.69%–70.70%、失业峰值 7.47%–11.72%、政府债务绝对值 ≤24.48%、家庭债务/GDP ≤42.04%、家庭资产/GDP ≤4.48×季度、缺口峰值 ≤6.59%、资源剩余 ≥55.7%、最大回撤 −3.41%～−7.59%）；与 seeds 100–107 合并 40 条宽范围 200 年路径全部通过门禁（增速 2.09%–2.52%、劳动份额 49.0%–70.7%、失业峰值 7.47%–11.72%、政府债务绝对值 ≤24.48%、家庭债务/GDP ≤42.04%、家庭资产/GDP ≤4.48×季度、缺口峰值 ≤9.21%、资源剩余 ≥55.7%、最大回撤 −3.41%～−7.59%）。
- `ensemble200y_wide50_combined40_summary.json`：由上面两个 wide50 200 年摘要合并派生的 40 路径摘要（40/40 门禁通过；增速 2.09%–2.52%、劳动份额 49.0%–70.7%、失业峰值 7.47%–11.72%、政府债务绝对值 ≤24.48%、家庭债务/GDP ≤42.04%、家庭资产/GDP ≤4.48×季度、缺口峰值 ≤9.21%、资源剩余 ≥55.7%、最大回撤 −3.41%～−7.59%）。
- `ensemble200y_wide50_ext2_summary.json`：宽范围 200 年进一步扩展集合（seeds 140–203，64 路径；**64/64 门禁通过**；elapsed 1,488.6s；增速 2.12%–2.54%、劳动份额 48.03%–70.36%、失业峰值 7.15%–14.72%、政府债务绝对值 ≤30.31%、家庭债务/GDP ≤45.33%、家庭资产/GDP ≤4.91×季度、缺口峰值 ≤10.05%、资源剩余 ≥61.2%、最大回撤 −3.6%～−29.9%）；与 seeds 100–139 合并 104 条宽范围 200 年路径全部通过门禁（增速 2.09%–2.54%、劳动份额 48.0%–70.7%、失业峰值 7.15%–14.72%、政府债务绝对值 ≤30.31%、家庭债务/GDP ≤45.33%、家庭资产/GDP ≤4.91×季度、缺口峰值 ≤10.05%、资源剩余 ≥55.7%、最大回撤 −3.4%～−29.9%）。
- `ensemble200y_wide50_combined104_summary.json`：由三个 wide50 200 年摘要合并派生的 104 路径摘要（104/104 门禁通过；增速 2.09%–2.54%、劳动份额 48.0%–70.7%、失业峰值 7.15%–14.72%、政府债务绝对值 ≤30.31%、家庭债务/GDP ≤45.33%、家庭资产/GDP ≤4.91×季度、缺口峰值 ≤10.05%、资源剩余 ≥55.7%、最大回撤 −3.4%～−29.9%）。
- `corner_probe_200y_summary.json`：4 个极值角点 200 年探针（`low_all`/`high_all`/`low_demand_high_tfp`/`high_share_low_tfp`，seed=42；4/4 门禁通过；elapsed 285.9s；Y_final 20,990–47,030、增速 2.08%–2.49%、劳动份额 49.15%–69.95%、失业峰值 6.62%–11.35%、家庭债务/GDP ≤43.9%、家庭资产/GDP ≤4.06×季度、缺口 ≤4.79%、资源剩余 ≥47.5%；`low_demand_high_tfp` 压力最大：政府债务绝对值 45.03%、最大回撤 −33.2%、资源降至 47.6%）。

复现说明：脚本在 import numpy 前默认设置 `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1`，固定单线程 BLAS 归约顺序；默认复跑 200 年主轨迹（139–144s）与 `summary.json`/`trajectory.csv` 逐位一致。若外部强制多线程 BLAS，末位浮点差异会累积（观测一次 Y_final≈38,463 vs 归档 38,403，门禁仍 8/8）；`config_hash` 不含线程数，跨 BLAS/线程数不保证位级一致。

复现命令（在仓库根目录）：

```bash
uv run python scripts/run_ussr_1922.py --progress-every 80
uv run python scripts/analyze_ussr_1922.py
uv run python scripts/ensemble_ussr_1922.py --seeds 42-49 --years 60 --jobs 8 --out-dir runs/ussr_1922_ensemble
uv run python scripts/ensemble_ussr_1922.py --seeds 42-73 --years 60 --jobs 8 --out-dir runs/ussr_1922_ensemble_32
uv run python scripts/ensemble_ussr_1922.py --seeds 100-131 --years 60 --jobs 8 \
  --target-range 0.50,0.65 --tfp-range 0.014,0.026 --migration-range 0.05,0.14 \
  --feedback-range 0.5,1.0 --resource-range 10000,50000 \
  --out-dir runs/ussr_1922_ensemble_32_wide50
uv run python scripts/ensemble_ussr_1922.py --seeds 42-49 --years 200 --jobs 8 --out-dir runs/ussr_1922_ensemble_200y
uv run python scripts/ensemble_ussr_1922.py --seeds 50-57 --years 200 --jobs 8 --out-dir runs/ussr_1922_ensemble_200y_b
uv run python scripts/ensemble_ussr_1922.py --seeds 58-73 --years 200 --jobs 8 --out-dir runs/ussr_1922_ensemble_200y_c
uv run python scripts/ensemble_ussr_1922.py --seeds 100-107 --years 200 --jobs 8 \
  --target-range 0.50,0.65 --tfp-range 0.014,0.026 --migration-range 0.05,0.14 \
  --feedback-range 0.5,1.0 --resource-range 10000,50000 \
  --out-dir runs/ussr_1922_ensemble_200y_wide50
uv run python scripts/ensemble_ussr_1922.py --seeds 108-139 --years 200 --jobs 8 \
  --target-range 0.50,0.65 --tfp-range 0.014,0.026 --migration-range 0.05,0.14 \
  --feedback-range 0.5,1.0 --resource-range 10000,50000 \
  --out-dir runs/ussr_1922_ensemble_200y_wide50_ext
uv run python scripts/ensemble_ussr_1922.py --seeds 140-203 --years 200 --jobs 16 \
  --target-range 0.50,0.65 --tfp-range 0.014,0.026 --migration-range 0.05,0.14 \
  --feedback-range 0.5,1.0 --resource-range 10000,50000 \
  --out-dir runs/ussr_1922_ensemble_200y_wide50_ext2
uv run python scripts/ensemble_ussr_1922.py --seeds 42-141 --years 60 --jobs 16 --out-dir runs/ussr_1922_ensemble_100
uv run python scripts/sensitivity_ussr_1922.py --years 200 --jobs 8 --out-dir runs/ussr_1922_sensitivity_200y_v05
uv run python scripts/sensitivity_ussr_1922.py --years 200 --jobs 6 \
  --variants saving_target_low,saving_target_high,saving_transition_slow,wealth_draw_none,asset_interest_none,erosion_on \
  --out-dir runs/ussr_1922_sensitivity_m28_extra
uv run python scripts/smoke_ussr_policy_cards.py --years 40 --jobs 4
uv run python scripts/run_ussr_pre_profit.py --out runs/ussr_1922_pre_profit_v05/summary.json
uv run python scripts/corner_probe_ussr_1922.py
```

## v0.4_m27（M2.7 家庭债务存量 + 利润—投资渠道，pack v0.4；历史归档）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：M2.7 最终 200 年结果（产出 343.3→38,044、劳动份额 52.41–59.71%、家庭债务 1929Q3 峰值 224.8 亿元 / 1928Q4 比率峰值 51.3%→1934Q4 归零）。
- `ensemble_summary.json`：8 路径 × 60 年（8/8；增速 3.98–4.48%、劳动份额 49.2–61.1%、失业峰值 7.06–8.89%、债务≤21.08%、家庭债务/GDP≤76.49%、资源≥94.99%）。
- `ensemble32_summary.json`：32 种子 × 60 年（32/32；增速 3.65–4.48%、劳动份额 48.9–62.5%、失业峰值 7.06–9.73%、债务≤22.12%、家庭债务/GDP≤80.68%、资源≥94.52%）。
- `ensemble32_wide48_summary.json`：宽范围 32 种子（seeds 100–131；32/32；增速 3.49–4.68%、劳动份额 47.9–69.3%、失业峰值 6.29–9.51%、债务≤22.77%、家庭债务/GDP≤83.27%、资源≥91.07%、最大回撤 −1.3%～−2.9%）。
- `sensitivity_200y_summary.json`：8 变体 200 年敏感性（8/8 门禁通过；elapsed 1593.6s；增速 2.12–2.54%、劳动份额 50.0–64.6%、失业峰值 6.16–8.09%、政府债务/GDP −22.5%～+20.0%、家庭债务/GDP ≤71.42%、资源剩余 ≥59.45%）。
- `pre_profit_200y_summary.json`：关闭利润—投资渠道对照（历史归档；M2.7 数值 `config_hash=bba368ed…` 仅在 commit `2c6101f`/pack v0.4/旧 realism 代码可复现；当前 HEAD 运行 `scripts/run_ussr_pre_profit.py` 会得到当前 pack 版本结果并在 note 中记录 `pack_version`；产出 38,572、家庭债务峰值/GDP 59.4%、门禁通过）。
- 历史说明：v0.4 归档对应 pack v0.4、schema `labor_share_target∈[0.48,0.65]` 与旧 M2.7 代码；当前 HEAD 的 schema 下界为 0.50，v0.4 的 wide48 命令（target 0.48–0.65）在当前 HEAD 会被 schema 校验拒绝，只作历史归档，不应视为当前可重跑命令。

## v0.3_m26（M2.6 第二轮细化，pack v0.3；历史归档，旧阈值/model 标签）

- `200y_summary.json`、`stylized_facts.json`、`trajectory.csv`：`scripts/run_ussr_1922.py` 的 200 年（800 季）结果（提交 `4d6acdb` 后、工资 trend exp 修正前的 M2.6 快照；产出 343.3→38,234，劳动份额 52.4–59.25%）。该归档的 `model` 字段沿用当时 `M2.5` 标签，`plausibility_gates` criterion 为旧阈值（u≤0.35、deficit≤0.20、debt≤2.0），只作历史对照。
- `ensemble_summary.json`：`scripts/ensemble_ussr_1922.py` 8 路径 × 60 年（8/8 门禁通过）。
- `sensitivity_200y_summary.json`：`scripts/sensitivity_ussr_1922.py --years 200` 8 个变体（8/8 门禁通过）。

所有输入只使用 1922 年初始环境与一般社会科学/马克思主义理论先验；不读取 1922 年后历史观测/事件/结果。详见 `docs/ussr_1922_long_run.md`、`docs/m28_household_assets.md`、`docs/m27_household_debt.md`、`docs/m26_secondary_audit.md`、`docs/m25_realism_audit.md`。
