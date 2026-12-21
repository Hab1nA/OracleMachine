# socsim（社会沙盘）

个人思想实验用社会模拟器：YAML 场景卡 + 中国粗颗粒参数包 → 基准 vs 反事实 → 离线 HTML 报告。

- 设计文档：`docs/superpowers/specs/2026-12-21-social-simulator-design.md`（v0.4.2）
- 当前状态：M0 脚手架 + M1 垂直切片（3 行业 × 6 职业组，固定价格/工资）
- 安装：`uv venv && uv pip install -e ".[dev]"`
- 校验场景：`uv run socsim validate scenarios/examples/01_slice_gov_spending.yaml`
- 运行切片：`uv run socsim run scenarios/examples/01_slice_gov_spending.yaml -o runs/slice_demo`
- 测试：`uv run pytest -q`
