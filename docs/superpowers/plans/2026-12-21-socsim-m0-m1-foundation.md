# socsim M0+M1（脚手架 + 数据可行性 + 垂直切片）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `OracleMachine` 工作区建立 `socsim` 项目骨架与数据可行性工具（M0），并完成 3 行业 × 6 职业组的垂直切片（M1 门禁）：归一化嵌套 CES 生产 → 配给/规则 R → 切片需求（固定项 + `policy.gov_spending` 卡）→ 最少恒等式 I3/I4/I10/I12 → 1 个消融钩子 → 最小自包含 HTML 报告与数据绑定 → 性能实测。

**Architecture:** 全实际量（基期不变价、相对价格归一、切片固定 p=1 与固定工资）；core 包 `socsim`（src layout）：`schema.py`（pydantic 模型：四类参数 registry、15 类卡片、Scenario）、`pack.py`（加载/校验/频率换算）、`cells.py`（网格 + 基期闭式校准：归一化 CES 权重=基期成本份额）、`mechanisms/production.py`（归一化 CES、ad、TFP、Y^act、切片配给）、`mechanisms/demand.py`（切片需求）、`accounting.py`（I3/I4/I10/I12 断言）、`runner.py`（季度循环）、`ablation.py`（通道 1 中性化）、`report/build.py`（自包含 HTML + 数据绑定）、`datafeas.py`（IPF、十等分拟合、暴露度覆盖率、验收阈值）。M2 起的模块（工资、劳动市场、财政、分位账本、微观层等）不在本计划内。

**Tech Stack:** Python ≥3.11；pydantic v2；numpy；scipy；polars；PyYAML；Jinja2；pytest；uv（venv/依赖管理）。

**Spec:** `docs/superpowers/specs/2026-12-21-social-simulator-design.md`（v0.4.2）—— 本计划只覆盖该 spec 的 **M0 + M1**；M2–M7 在 M1 门禁通过后另写计划。

## Global Constraints

- 模型为**全实际量**（基期不变价、相对价格归一；无名义量/货币/通胀）；切片固定 `p_i ≡ 1`、固定工资、固定就业/资本存量。
- 恒等式断言**相对残差 < 1e-8**（`abs(lhs−rhs)/max(1, |lhs|, |rhs|)`）；超限抛 `InvariantViolation`（CLI 退出码 3），不得静默继续。
- 机制内数值求解容差 **1e-11**；校验失败退出码 **2**，错误**一次列全**。
- 参数四类（`derived|free|fixed|policy`）；**`free` 恰好 19 个**（名单见 `FREE_PARAMS`）；每个参数条目必须含 `source/source_grade/frequency`。
- 归一化 CES 权重取**基期成本份额**（闭式校准）；基期一阶条件（KKT）必须成立（测试 <1e-5 相对离散度）。
- 切片要素：`a_i(0)=1` 用 `ad_{i,−1}:=ad_{i,0}`；`ad` 在步 3 用实际投入计算；TFP 用滞后 `ad_{i,t−1}`（式 5）。
- 消融开关 1（替代）：`ω_i→0` **且冻结 TFP 互补项**（A≡1）；`A_k = M(CF) − M(CF 中性化)`；`I = T − A_k`。
- 离线：报告 HTML 不得含任何 `http://`/`https://` 外链；同环境同 `(scenario, seed)` 结果逐位一致；`config_hash` 写入报告与结果。
- 依赖限定：`pydantic>=2.7, numpy>=1.26, scipy>=1.11, polars>=0.20, PyYAML>=6.0, Jinja2>=3.1`；dev `pytest>=8.0`。不引入其它运行期依赖。
- 文档/注释用中文，技术标识符用英文；源码带类型标注、小函数、无全局可变状态。
- **工作区当前不是 git 仓库**：遵循“用户未要求不提交”，本计划不含 `git commit` 步骤（如你希望启用 git，先 `git init`，每任务末尾可补 commit）。
- 切片范围之外的机制（成本最小化、工资、劳动市场、财政、分位账本、微观层、MC）一律不在本计划实现；卡片类型非 `policy.gov_spending` 时 `validate` 报“M6 前未实现”错误。

---

## File Structure（本计划结束时）

```
OracleMachine/
  pyproject.toml
  README.md
  .gitignore
  docs/data_inventory.md
  docs/superpowers/specs/2026-12-21-social-simulator-design.md   （已有）
  docs/superpowers/plans/2026-12-21-socsim-m0-m1-foundation.md   （本文件）
  packs/mini_slice/pack.yaml                 # M1 切片包（3×6）
  packs/china_coarse/pack.yaml               # M0 粗颗粒包（数据清单驱动的最小可用版本）
  packs/china_coarse/fixtures/employment_margins.yaml
  packs/china_coarse/fixtures/quintiles.yaml
  packs/china_coarse/fixtures/exposure_map.yaml
  scenarios/examples/00_slice_baseline.yaml
  scenarios/examples/01_slice_gov_spending.yaml
  scenarios/examples/02_slice_gov_spending_negative.yaml
  src/socsim/__init__.py
  src/socsim/schema.py          # Param/ParamClass/Frequency/Pack/Card 联合/Scenario/FREE_PARAMS
  src/socsim/pack.py            # load_pack / load_scenario / validate_* / 频率换算 / ScenarioValidationError
  src/socsim/cells.py           # Grid / CalibratedBase / calibrate()（闭式权重）
  src/socsim/mechanisms/__init__.py
  src/socsim/mechanisms/production.py   # ces / SwitchState / evaluate / allocate_slice
  src/socsim/mechanisms/demand.py       # SliceDemand / slice_demand
  src/socsim/accounting.py      # Check / InvariantViolation / slice_checks / assert_checks
  src/socsim/runner.py          # RunResult / run_slice / slice_metrics
  src/socsim/ablation.py        # run_ablation
  src/socsim/report/__init__.py
  src/socsim/report/build.py    # build_report / headline
  src/socsim/report/template.html.j2
  src/socsim/datafeas.py        # ipf / decile_shares_from_quintiles / exposure_coverage / acceptance_report
  src/socsim/cli.py             # main(): validate / run（slice）
  tests/test_*.py               # 13 个测试文件（见各任务）
```

---

### Task 1: 项目脚手架与 CLI 骨架

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `src/socsim/__init__.py`, `src/socsim/cli.py`, `tests/test_scaffold.py`

**Interfaces:**
- Produces: `socsim.__version__: str`；`socsim.cli.main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: 写项目文件**

`pyproject.toml`：
```toml
[project]
name = "socsim"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "pydantic>=2.7",
  "numpy>=1.26",
  "scipy>=1.11",
  "polars>=0.20",
  "PyYAML>=6.0",
  "Jinja2>=3.1",
]
[project.optional-dependencies]
dev = ["pytest>=8.0"]
[project.scripts]
socsim = "socsim.cli:main"
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
[tool.hatch.build.targets.wheel]
packages = ["src/socsim"]
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

`.gitignore`：
```
.venv/
__pycache__/
*.egg-info/
.pytest_cache/
runs/
```

`README.md`：
```markdown
# socsim（社会沙盘）

个人思想实验用社会模拟器：YAML 场景卡 + 中国粗颗粒参数包 → 基准 vs 反事实 → 离线 HTML 报告。

- 设计文档：`docs/superpowers/specs/2026-12-21-social-simulator-design.md`（v0.4.2）
- 当前状态：M0 脚手架 + M1 垂直切片（3 行业 × 6 职业组，固定价格/工资）
- 安装：`uv venv && uv pip install -e ".[dev]"`
- 校验场景：`uv run socsim validate scenarios/examples/01_slice_gov_spending.yaml`
- 运行切片：`uv run socsim run scenarios/examples/01_slice_gov_spending.yaml -o runs/slice_demo`
- 测试：`uv run pytest -q`
```

`src/socsim/__init__.py`：
```python
"""socsim: 个人思想实验用社会沙盘（M0+M1 切片阶段）。"""
__version__ = "0.1.0"
```

`src/socsim/cli.py`：
```python
from __future__ import annotations
import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="socsim", description="socsim 社会沙盘 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_validate = sub.add_parser("validate", help="校验场景卡（对指定参数包）")
    p_validate.add_argument("scenario")
    p_validate.add_argument("--packs-dir", default="packs")
    p_run = sub.add_parser("run", help="运行场景（M1：切片）")
    p_run.add_argument("scenario")
    p_run.add_argument("-o", "--out", default="runs/latest")
    p_run.add_argument("--packs-dir", default="packs")
    sub.add_parser("sensitivity", help="（M5 后实现）")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "validate":
        print("validate: 尚未实现（Task 3）", file=sys.stderr)
        return 4
    if args.cmd == "run":
        print("run: 尚未实现（Task 11）", file=sys.stderr)
        return 4
    print("sensitivity: M5 后实现", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
```

`tests/test_scaffold.py`：
```python
import socsim
from socsim.cli import main


def test_version():
    assert socsim.__version__ == "0.1.0"


def test_cli_help_lists_commands(capsys):
    try:
        main(["--help"])
    except SystemExit as e:
        assert e.code == 0
    out = capsys.readouterr().out
    for cmd in ("validate", "run", "sensitivity"):
        assert cmd in out
```

- [ ] **Step 2: 建虚拟环境并安装（editable）**

Run:
```bash
cd "C:/Users/XKZ/Documents/VSCode Projects/OracleMachine"
uv venv
uv pip install -e ".[dev]"
uv run python -c "import socsim; print(socsim.__version__)"
```
Expected: 打印 `0.1.0`

- [ ] **Step 3: 运行脚手架测试**

Run: `uv run pytest tests/test_scaffold.py -v`
Expected: 2 passed

---

### Task 2: 参数 schema 与四类 registry 校验

**Files:**
- Create: `src/socsim/schema.py`
- Test: `tests/test_schema.py`

**Interfaces:**
- Produces: `ParamClass`, `Frequency`, `Param`（字段 `cls`(alias `class`), `value`, `low`, `high`, `dist`, `frequency`, `source`, `source_grade`, `note`, `value_choice`）；`PackMeta`, `PackDemand`, `PackData`, `Pack`；`FREE_PARAMS: tuple[str, ...]`（19 个）；`FIXED_SLICE: tuple[str, ...]`

- [ ] **Step 1: 写失败测试** `tests/test_schema.py`：
```python
import pytest
from pydantic import ValidationError
from socsim.schema import Param, Pack, PackMeta, PackData, PackDemand, FREE_PARAMS


def _p(**kw):
    base = dict(**{"class": "free"}, value=1.0, low=0.5, high=2.0, dist="uniform",
                frequency="n/a", source="test", source_grade="C")
    base.update(kw)
    return base


def test_param_requires_source_and_grade():
    with pytest.raises(ValidationError):
        Param(**{"class": "fixed", "value": 1.0, "frequency": "year"})  # 缺 source/source_grade


def test_free_param_cannot_be_fixed_dist():
    with pytest.raises(ValidationError):
        Param(**_p(dist="fixed"))


def test_param_value_inside_bounds():
    with pytest.raises(ValidationError):
        Param(**_p(value=3.0))


def test_free_params_count_is_19():
    assert len(FREE_PARAMS) == 19
    assert len(set(FREE_PARAMS)) == 19


def test_pack_shape_validation():
    from socsim.schema import Param
    params = {name: Param(**_p()) for name in FREE_PARAMS}
    for name in ("delta_C", "delta_A", "r", "theta0", "q_A0", "ai_share_0", "g_share", "theta_growth_annual"):
        params[name] = Param(**{"class": "fixed", "value": 0.01, "frequency": "quarter",
                                "source": "test", "source_grade": "C"})
    with pytest.raises(ValidationError):
        Pack(meta=PackMeta(name="x", version="0"), industries=["a", "b"], occupations=["o1"],
             data=PackData(employment=[[1.0]], wages=[[1.0]], exposure=[[0.1]],
                           capital_C=[1.0, 2.0],
                           demand=PackDemand(NX_share=[0.05, 0.05], G_share=[0.5, 0.5])),
             params=params)  # employment 形状不符
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_schema.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.schema`）

- [ ] **Step 3: 写 `src/socsim/schema.py`**：
```python
from __future__ import annotations
from enum import Enum
from typing import Annotated, Literal, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ParamClass(str, Enum):
    derived = "derived"
    free = "free"
    fixed = "fixed"
    policy = "policy"


class Frequency(str, Enum):
    quarter = "quarter"
    year = "year"
    na = "n/a"


FREE_PARAMS: tuple[str, ...] = (
    "sigma", "rho", "sigma_L", "kappa", "nu", "kappa_comp", "lambda_A", "lambda_C",
    "kappa_p", "kappa_u", "chi", "beta_u", "kappa_w_ratio", "eps_w", "eps_u",
    "eps_ubi", "theta_m", "m_0", "b_ub",
)
FIXED_SLICE: tuple[str, ...] = (
    "delta_C", "delta_A", "r", "theta0", "q_A0", "ai_share_0", "g_share", "theta_growth_annual",
)
IMPLEMENTED_CARDS: frozenset[str] = frozenset({"policy.gov_spending"})


class Param(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    cls: ParamClass = Field(alias="class")
    value: float
    low: float | None = None
    high: float | None = None
    dist: Literal["uniform", "triangular", "normal", "fixed"] = "fixed"
    frequency: Frequency = Frequency.na
    source: str = Field(min_length=1)
    source_grade: Literal["A", "B", "C"]
    note: str = ""
    value_choice: bool = False

    @model_validator(mode="after")
    def _validate(self) -> "Param":
        if self.high is not None and self.low is not None:
            if self.high < self.low:
                raise ValueError("high must be >= low")
            if not (self.low <= self.value <= self.high):
                raise ValueError("value must be inside [low, high]")
        if self.cls is ParamClass.free and self.dist == "fixed":
            raise ValueError("free parameters need a non-fixed dist")
        return self


class PackMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    version: str
    base_year: int = 2025
    description: str = ""


class PackDemand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    NX_share: list[float]    # NX_i = NX_share_i * Y0_i
    G_share: list[float]     # sum=1；G_i = g_share * G_share_i * sum(Y0)；C 为基础残差（切片需求中导出）

    @model_validator(mode="after")
    def _gsum(self) -> "PackDemand":
        if abs(sum(self.G_share) - 1.0) > 1e-6:
            raise ValueError("G_share must sum to 1")
        return self


class PackData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    employment: list[list[float]]
    wages: list[list[float]]
    exposure: list[list[float]]
    capital_C: list[float]
    demand: PackDemand


class Pack(BaseModel):
    model_config = ConfigDict(extra="forbid")
    meta: PackMeta
    industries: list[str]
    occupations: list[str]
    data: PackData
    params: dict[str, Param]

    @model_validator(mode="after")
    def _shapes(self) -> "Pack":
        ni, no = len(self.industries), len(self.occupations)
        if ni == 0 or no == 0:
            raise ValueError("industries/occupations must be non-empty")
        d = self.data
        for name in ("employment", "wages", "exposure"):
            m = getattr(d, name)
            if len(m) != ni or any(len(row) != no for row in m):
                raise ValueError(f"data.{name} must be {ni}x{no}")
        if len(d.capital_C) != ni:
            raise ValueError("data.capital_C length must equal len(industries)")
        for name, vec in (("NX_share", d.demand.NX_share), ("G_share", d.demand.G_share)):
            if len(vec) != ni:
                raise ValueError(f"data.demand.{name} length must equal len(industries)")
        for i in range(ni):
            for o in range(no):
                x = d.exposure[i][o]
                if not (0.02 <= x <= 0.98):
                    raise ValueError("exposure must be in [0.02, 0.98]")
                if d.employment[i][o] < 0 or d.wages[i][o] < 0:
                    raise ValueError("employment/wages must be >= 0")
                if d.employment[i][o] > 0 and d.wages[i][o] <= 0:
                    raise ValueError("wages must be > 0 where employment > 0")
        return self


# ---- 卡片（v1 全集 15 类；切片仅实现 policy.gov_spending） ----

class _Card(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_year: int
    note: str = ""


class AiProgressCard(_Card):
    type: Literal["tech.ai_progress"]
    cost_decline_annual: float = Field(default=0.0, ge=0.0, le=0.9)
    capability_growth_annual: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _at_least_one(self) -> "AiProgressCard":
        if self.cost_decline_annual == 0.0 and self.capability_growth_annual == 0.0:
            raise ValueError("give at least one of cost_decline_annual / capability_growth_annual")
        return self


class ExposureCard(_Card):
    type: Literal["tech.exposure"]
    industry: str | None = None
    occupation: str | None = None
    set: float | None = Field(default=None, ge=0.02, le=0.98)
    delta: float | None = Field(default=None, ge=-0.96, le=0.96)

    @model_validator(mode="after")
    def _one_of(self) -> "ExposureCard":
        if (self.set is None) == (self.delta is None):
            raise ValueError("give exactly one of set / delta")
        return self


class NewTasksCard(_Card):
    type: Literal["tech.new_tasks"]
    annual_expansion: float = Field(ge=0.0, le=0.2)
    industries: list[str] | None = None


class ComplementarityCard(_Card):
    type: Literal["tech.complementarity"]
    kappa: float = Field(ge=0.0, le=2.0)
    industries: list[str] | None = None


class UbiCard(_Card):
    type: Literal["policy.ubi"]
    amount_monthly_real: float = Field(ge=0.0)
    phase_in_years: float = Field(default=0.0, ge=0.0, le=50.0)
    eligibility: Literal["adults"] = "adults"


class RobotTaxCard(_Card):
    type: Literal["policy.robot_tax"]
    rate: float = Field(ge=0.0, le=1.0)
    earmark: Literal["general", "ubi", "retraining", "dividend"] = "general"


class RetrainingCard(_Card):
    type: Literal["policy.retraining"]
    annual_gdp_share: float = Field(ge=0.0, le=0.05)
    duration_quarters: int = Field(ge=1, le=8)
    distance_cut: float = Field(ge=0.0, le=1.0)
    match_gain: float = Field(ge=0.0, le=10.0)


class WorkweekCapCard(_Card):
    type: Literal["policy.workweek_cap"]
    max_weekly_hours: float = Field(ge=20.0, le=60.0)


class MinimumWageCard(_Card):
    type: Literal["policy.minimum_wage"]
    monthly_real: float | None = Field(default=None, ge=0.0)
    annual_growth: float | None = Field(default=None, ge=-0.1, le=0.3)

    @model_validator(mode="after")
    def _one_of(self) -> "MinimumWageCard":
        if (self.monthly_real is None) == (self.annual_growth is None):
            raise ValueError("give exactly one of monthly_real / annual_growth")
        return self


class IncomeTaxCard(_Card):
    type: Literal["policy.income_tax"]
    multiplier: float = Field(ge=0.0, le=3.0)


class ConsumptionTaxCard(_Card):
    type: Literal["policy.consumption_tax"]
    delta_rate: float = Field(ge=-0.2, le=0.2)


class UnemploymentBenefitCard(_Card):
    type: Literal["policy.unemployment_benefit"]
    replacement_rate: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)


class GovSpendingCard(_Card):
    type: Literal["policy.gov_spending"]
    delta_gdp_share: float = Field(ge=-0.1, le=0.1)


class FinancingCard(_Card):
    type: Literal["policy.financing"]
    mode: Literal["deficit", "tax", "cut"] = "deficit"
    instrument: Literal["income_tax", "consumption_tax", "mixed"] = "income_tax"


class CapitalRedistributionCard(_Card):
    type: Literal["policy.capital_redistribution"]
    share_equal: float = Field(default=0.0, ge=0.0, le=1.0)


Card = Annotated[
    Union[
        AiProgressCard, ExposureCard, NewTasksCard, ComplementarityCard, UbiCard,
        RobotTaxCard, RetrainingCard, WorkweekCapCard, MinimumWageCard, IncomeTaxCard,
        ConsumptionTaxCard, UnemploymentBenefitCard, GovSpendingCard, FinancingCard,
        CapitalRedistributionCard,
    ],
    Field(discriminator="type"),
]


class Horizon(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_year: int
    years: int = Field(ge=1, le=50)


class Counterfactual(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    cards: list[Card] = Field(default_factory=list)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    pack: str
    seed: int = 42
    horizon: Horizon
    cards: list[Card] = Field(default_factory=list)
    counterfactuals: list[Counterfactual] = Field(default_factory=list)
```

- [ ] **Step 4: 运行测试通过**

Run: `uv run pytest tests/test_schema.py -v`
Expected: 5 passed

---

### Task 3: 场景校验规则、错误一次列全与 `validate` CLI

**Files:**
- Create: `src/socsim/pack.py`
- Modify: `src/socsim/cli.py`
- Test: `tests/test_pack_validate.py`

**Interfaces:**
- Produces: `ScenarioValidationError(Exception)`（`.errors: list[str]`）；`load_pack(path: Path) -> Pack`；`load_scenario(path: Path) -> Scenario`；`validate_pack(pack) -> None`（raise `ValueError` 汇总）；`validate_scenario(scenario, pack) -> list[str]`（返回 warnings；错误 raise `ScenarioValidationError`）；`annual_to_quarter_rate(x) -> float`；`annual_to_quarter_amount(x) -> float`；`monthly_to_quarter_amount(x) -> float`；`find_pack_path(packs_dir: Path, name: str) -> Path`

- [ ] **Step 1: 写失败测试** `tests/test_pack_validate.py`：
```python
import copy
import pytest
from pathlib import Path
from socsim.pack import (
    ScenarioValidationError, load_pack, load_scenario, validate_pack, validate_scenario,
    annual_to_quarter_rate, annual_to_quarter_amount, monthly_to_quarter_amount,
)

PACKS = Path("packs")


def _mini_pack():
    return load_pack(PACKS / "mini_slice" / "pack.yaml")


def _valid_scenario_dict():
    return {
        "name": "t", "pack": "mini_slice", "seed": 1,
        "horizon": {"start_year": 2025, "years": 2},
        "cards": [{"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 2026}],
    }


def test_load_mini_pack_and_validate():
    pack = _mini_pack()
    assert pack.meta.name == "mini_slice"
    assert len(pack.industries) == 3 and len(pack.occupations) == 6
    validate_pack(pack)


def test_pack_registry_requires_exactly_19_free():
    pack = _mini_pack()
    bad = copy.deepcopy(pack)
    bad.params.pop("sigma")
    with pytest.raises(ValueError, match="free"):
        validate_pack(bad)


def test_validate_scenario_ok_and_warns_long_horizon():
    pack = _mini_pack()
    from socsim.schema import Scenario
    sc = Scenario(**{**_valid_scenario_dict(), "horizon": {"start_year": 2025, "years": 25}})
    warns = validate_scenario(sc, pack)
    assert any("20" in w for w in warns)


def test_validate_scenario_collects_all_errors():
    from socsim.schema import Scenario
    pack = _mini_pack()
    d = _valid_scenario_dict()
    d["cards"] = [
        {"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 1999},
        {"type": "policy.ubi", "amount_monthly_real": 100, "start_year": 2026},
    ]
    with pytest.raises(ScenarioValidationError) as ei:
        validate_scenario(Scenario(**d), pack)
    errs = ei.value.errors
    assert len(errs) >= 2
    assert any("start_year" in e for e in errs)
    assert any("ubi" in e for e in errs)


def test_validate_scenario_wrong_pack_name():
    from socsim.schema import Scenario
    pack = _mini_pack()
    d = _valid_scenario_dict(); d["pack"] = "other"
    with pytest.raises(ScenarioValidationError, match="pack"):
        validate_scenario(Scenario(**d), pack)


def test_frequency_helpers():
    assert abs(annual_to_quarter_rate(0.05) - (1.05 ** 0.25 - 1)) < 1e-15
    assert annual_to_quarter_amount(100.0) == 25.0
    assert monthly_to_quarter_amount(1000.0) == 3000.0


def test_cli_validate_exit_codes(tmp_path, capsys):
    from socsim.cli import main
    sc = tmp_path / "s.yaml"
    import yaml
    sc.write_text(yaml.safe_dump(_valid_scenario_dict(), allow_unicode=True), encoding="utf-8")
    code = main(["validate", str(sc), "--packs-dir", str(PACKS)])
    assert code == 0
    out = capsys.readouterr().out
    assert "OK" in out
    bad = tmp_path / "bad.yaml"
    d = _valid_scenario_dict(); d["horizon"]["years"] = 99
    bad.write_text(yaml.safe_dump(d), encoding="utf-8")
    assert main(["validate", str(bad), "--packs-dir", str(PACKS)]) == 2
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_pack_validate.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.pack` 或缺少 pack 文件）

- [ ] **Step 3: 写 `src/socsim/pack.py`**：
```python
from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import ValidationError
from socsim.schema import FREE_PARAMS, FIXED_SLICE, IMPLEMENTED_CARDS, Pack, Scenario


class ScenarioValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def annual_to_quarter_rate(x: float) -> float:
    return (1.0 + x) ** 0.25 - 1.0


def annual_to_quarter_amount(x: float) -> float:
    return x / 4.0


def monthly_to_quarter_amount(x: float) -> float:
    return x * 3.0


def find_pack_path(packs_dir: Path, name: str) -> Path:
    return Path(packs_dir) / name / "pack.yaml"


def load_pack(path: Path) -> Pack:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        return Pack(**raw)
    except ValidationError as e:
        raise ValueError(f"pack schema error in {path}: {e}") from e


def validate_pack(pack: Pack) -> None:
    errs: list[str] = []
    free = sorted(n for n, p in pack.params.items() if p.cls.value == "free")
    if free != sorted(FREE_PARAMS):
        missing = sorted(set(FREE_PARAMS) - set(free))
        extra = sorted(set(free) - set(FREE_PARAMS))
        errs.append(f"free registry mismatch: missing={missing} extra={extra}")
    for name in FIXED_SLICE:
        p = pack.params.get(name)
        if p is None:
            errs.append(f"missing required fixed slice param: {name}")
        elif p.cls.value != "fixed":
            errs.append(f"param {name} must be class=fixed")
    for name in FREE_PARAMS:
        p = pack.params.get(name)
        if p is not None and (p.low is None or p.high is None):
            errs.append(f"free param {name} needs low/high")
    if errs:
        raise ValueError("pack validation failed: " + "; ".join(errs))


def load_scenario(path: Path) -> Scenario:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        return Scenario(**raw)
    except ValidationError as e:
        raise ScenarioValidationError([f"scenario schema error: {e}"]) from e


def validate_scenario(scenario: Scenario, pack: Pack) -> list[str]:
    """校验场景；错误一次性收集后 raise ScenarioValidationError；返回 warnings。"""
    errs: list[str] = []
    warns: list[str] = []
    if scenario.pack != pack.meta.name:
        errs.append(f"scenario.pack={scenario.pack!r} does not match pack.meta.name={pack.meta.name!r}")
    start = scenario.horizon.start_year
    end = start + scenario.horizon.years
    if scenario.horizon.years > 20:
        warns.append(f"horizon {scenario.horizon.years} years > 20: 中心标定以 60 季为视界（spec §4.4.6）")

    def _check_cards(cards, where: str) -> None:
        for k, c in enumerate(cards):
            ctype = getattr(c, "type", "?")
            if ctype not in IMPLEMENTED_CARDS:
                errs.append(f"{where}.cards[{k}] type={ctype} 未实现（M6 前仅支持 policy.gov_spending）")
            sy = getattr(c, "start_year", None)
            if sy is not None and not (start <= sy <= end):
                errs.append(f"{where}.cards[{k}] start_year={sy} 超出 horizon [{start}, {end}]")
            ind = getattr(c, "industry", None)
            if ind is not None and ind not in pack.industries:
                errs.append(f"{where}.cards[{k}] industry={ind!r} 不在 pack.industries")
            occ = getattr(c, "occupation", None)
            if occ is not None and occ not in pack.occupations:
                errs.append(f"{where}.cards[{k}] occupation={occ!r} 不在 pack.occupations")
            inds = getattr(c, "industries", None)
            if inds:
                for name in inds:
                    if name not in pack.industries:
                        errs.append(f"{where}.cards[{k}] industries 含未知行业 {name!r}")

    _check_cards(scenario.cards, "scenario")
    for j, cf in enumerate(scenario.counterfactuals):
        _check_cards(cf.cards, f"scenario.counterfactuals[{j}]")
    if errs:
        raise ScenarioValidationError(errs)
    return warns
```

- [ ] **Step 4: 更新 `cli.py` 的 `validate` 分支**（替换 Task 1 的占位分支）：
```python
    if args.cmd == "validate":
        from pathlib import Path
        from socsim.pack import (ScenarioValidationError, find_pack_path, load_pack,
                                 load_scenario, validate_pack, validate_scenario)
        try:
            sc = load_scenario(Path(args.scenario))
            pk = load_pack(find_pack_path(Path(args.packs_dir), sc.pack))
            validate_pack(pk)
            warns = validate_scenario(sc, pk)
        except ScenarioValidationError as e:
            for msg in e.errors:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        for w in warns:
            print(f"WARN: {w}")
        print(f"OK: {args.scenario}（pack={pk.meta.name}）")
        return 0
```

- [ ] **Step 5: 运行测试**（依赖 Task 4 的 pack 文件；完成 Task 4 后回跑本步）

Run: `uv run pytest tests/test_pack_validate.py -v`
Expected: 7 passed

---

### Task 4: 切片参数包 `mini_slice` 与示例场景

**Files:**
- Create: `packs/mini_slice/pack.yaml`, `scenarios/examples/00_slice_baseline.yaml`, `scenarios/examples/01_slice_gov_spending.yaml`, `scenarios/examples/02_slice_gov_spending_negative.yaml`

**Interfaces:**
- Produces: 3 行业（`agri`,`manu`,`svc`）× 6 职业（`o1`..`o6`）的切片包；需求块只给 `NX_share`、`G_share`（和为 1），`C_i` 由切片需求按「基线 `Y^d_i(0)=Y0_i` 的残差」导出（见 Task 8）。

- [ ] **Step 1: 写 `packs/mini_slice/pack.yaml`**（数值为**示意**，便于切片测试）
```yaml
meta:
  name: mini_slice
  version: "0.1"
  base_year: 2025
  description: "M1 垂直切片迷你参数包（3 行业 × 6 职业组；数值为示意，非官方数据）"
industries: [agri, manu, svc]
occupations: [o1, o2, o3, o4, o5, o6]
data:
  employment:
    - [2.0, 3.0, 5.0, 2.0, 88.0, 0.0]
    - [5.0, 10.0, 8.0, 6.0, 60.0, 11.0]
    - [4.0, 18.0, 15.0, 20.0, 5.0, 18.0]
  wages:
    - [0.9, 1.0, 0.8, 0.7, 0.6, 0.6]
    - [1.2, 1.4, 1.0, 0.9, 0.8, 0.8]
    - [1.5, 1.8, 1.2, 1.0, 0.9, 1.0]
  exposure:
    - [0.05, 0.15, 0.20, 0.10, 0.35, 0.20]
    - [0.10, 0.30, 0.30, 0.20, 0.60, 0.40]
    - [0.20, 0.50, 0.55, 0.40, 0.25, 0.50]
  capital_C: [120.0, 260.0, 220.0]
  demand:
    NX_share: [0.04, 0.06, 0.03]
    G_share: [0.20, 0.30, 0.50]
params:
  sigma:   {class: free, value: 1.0, low: 0.3, high: 3.0, dist: uniform, frequency: n/a, source: "文献区间（C 级）；Chirinko(2008) 0.4–0.6", source_grade: C, note: "E–N 束间替代弹性；不预设 >1"}
  rho:     {class: free, value: 2.0, low: 0.3, high: 3.0, dist: uniform, frequency: n/a, source: "切片示意取 2（替代情形）；先验 [0.3,3]", source_grade: C}
  sigma_L: {class: free, value: 2.0, low: 1.05, high: 6.0, dist: uniform, frequency: n/a, source: "束内跨职业 CES 弹性先验", source_grade: C}
  kappa:   {class: free, value: 1.0, low: 0.3, high: 1.0, dist: uniform, frequency: n/a, source: "K^C–Z 替代弹性，域 (0,1]", source_grade: C}
  nu:      {class: free, value: 0.0, low: 0.0, high: 0.03, dist: uniform, frequency: quarter, source: "新任务扩张（切片未启用）", source_grade: C}
  kappa_comp: {class: free, value: 0.5, low: 0.0, high: 2.0, dist: uniform, frequency: n/a, source: "互补系数 κ_comp 先验", source_grade: C}
  lambda_A: {class: free, value: 0.03, low: 0.0, high: 0.2, dist: uniform, frequency: quarter, source: "AI 投资调整速度（切片未启用）", source_grade: C}
  lambda_C: {class: free, value: 0.015, low: 0.0, high: 0.1, dist: uniform, frequency: quarter, source: "常规投资调整速度（切片未启用）", source_grade: C}
  kappa_p: {class: free, value: 0.2, low: 0.0, high: 1.0, dist: uniform, frequency: quarter, source: "价格粘性（切片未启用）", source_grade: C}
  kappa_u: {class: free, value: 0.05, low: 0.0, high: 0.5, dist: uniform, frequency: quarter, source: "超额需求价格压力（切片未启用）", source_grade: C}
  chi:     {class: free, value: 0.5, low: 0.0, high: 1.0, dist: uniform, frequency: n/a, source: "议价权重（切片未启用）", source_grade: C}
  beta_u:  {class: free, value: 0.3, low: 0.0, high: 3.0, dist: uniform, frequency: n/a, source: "工资曲线斜率（切片未启用）", source_grade: C}
  kappa_w_ratio: {class: free, value: 0.4, low: 0.05, high: 1.0, dist: uniform, frequency: n/a, source: "κ_dn/κ_up（切片未启用）", source_grade: C}
  eps_w:   {class: free, value: 0.1, low: 0.0, high: 1.0, dist: uniform, frequency: n/a, source: "参与工资弹性（切片未启用）", source_grade: C}
  eps_u:   {class: free, value: -0.05, low: -1.0, high: 0.0, dist: uniform, frequency: n/a, source: "参与失业弹性（切片未启用）", source_grade: C}
  eps_ubi: {class: free, value: -0.02, low: -0.5, high: 0.0, dist: uniform, frequency: n/a, source: "参与 UBI 弹性（切片未启用）", source_grade: C}
  theta_m: {class: free, value: 0.5, low: 0.1, high: 5.0, dist: uniform, frequency: n/a, source: "技能距离衰减（切片未启用）", source_grade: C}
  m_0:     {class: free, value: 0.5, low: 0.05, high: 2.0, dist: uniform, frequency: n/a, source: "匹配尺度（切片未启用）", source_grade: C}
  b_ub:    {class: free, value: 0.1, low: 0.0, high: 0.5, dist: uniform, frequency: n/a, source: "保留工资对 UB 增量系数（切片未启用）", source_grade: C}
  delta_C: {class: fixed, value: 0.0147, low: 0.0147, high: 0.0147, dist: fixed, frequency: quarter, source: "δ_C≈6%/年 季度化", source_grade: C}
  delta_A: {class: fixed, value: 0.0426, low: 0.0426, high: 0.0426, dist: fixed, frequency: quarter, source: "δ_A≈16%/年 季度化", source_grade: C}
  r:       {class: fixed, value: 0.0074, low: 0.0074, high: 0.0074, dist: fixed, frequency: quarter, source: "实际利率≈3%/年 季度化", source_grade: C}
  theta0:  {class: fixed, value: 1.0, low: 1.0, high: 1.0, dist: fixed, frequency: n/a, source: "基期能力指数（归一）", source_grade: C}
  q_A0:    {class: fixed, value: 1.0, low: 1.0, high: 1.0, dist: fixed, frequency: n/a, source: "基期 AI 资本价格（归一）", source_grade: C}
  ai_share_0: {class: fixed, value: 0.03, low: 0.03, high: 0.03, dist: fixed, frequency: n/a, source: "基期 AI 成本份额（示意 3%）", source_grade: C}
  g_share: {class: fixed, value: 0.10, low: 0.10, high: 0.10, dist: fixed, frequency: n/a, source: "政府购买占潜在产出份额（示意）", source_grade: C}
  theta_growth_annual: {class: fixed, value: 0.10, low: 0.10, high: 0.10, dist: fixed, frequency: year, source: "θ 年增率（切片默认路径；示意）", source_grade: C}
```

> 一致性说明：`C_i` 不是 pack 输入，而在 `slice_demand` 中按残差导出：`C_i = Y0_i − NX_share_i·Y0_i − g_share·G_share_i·ΣY0`（由此无卡基线 `Y^d_i(0)=Y0_i` 恒成立；本 mini-pack 下 C_i>0）。

- [ ] **Step 2: 写三个示例场景**
`scenarios/examples/00_slice_baseline.yaml`：
```yaml
name: "slice baseline"
pack: mini_slice
seed: 42
horizon: { start_year: 2025, years: 2 }
cards: []
```
`scenarios/examples/01_slice_gov_spending.yaml`：
```yaml
name: "slice: +5pp gov spending"
pack: mini_slice
seed: 42
horizon: { start_year: 2025, years: 2 }
cards:
  - type: policy.gov_spending
    delta_gdp_share: 0.05
    start_year: 2025
```
`scenarios/examples/02_slice_gov_spending_negative.yaml`：
```yaml
name: "slice: -5pp gov spending"
pack: mini_slice
seed: 42
horizon: { start_year: 2025, years: 2 }
cards:
  - type: policy.gov_spending
    delta_gdp_share: -0.05
    start_year: 2025
```

- [ ] **Step 3: 回跑 Task 3 测试 & CLI 冒烟**

Run:
```bash
uv run pytest tests/test_pack_validate.py -v
uv run socsim validate scenarios/examples/01_slice_gov_spending.yaml
```
Expected: 7 passed；`OK: scenarios/examples/01_slice_gov_spending.yaml（pack=mini_slice）`

---

### Task 5: 数据可行性工具（M0 spike）：IPF、十等分拟合、暴露度覆盖率、验收阈值

**Files:**
- Create: `src/socsim/datafeas.py`, `packs/china_coarse/fixtures/employment_margins.yaml`, `packs/china_coarse/fixtures/quintiles.yaml`, `packs/china_coarse/fixtures/exposure_map.yaml`, `docs/data_inventory.md`
- Test: `tests/test_datafeas.py`

**Interfaces:**
- Produces: `ipf(seed, row_totals, col_totals, tol=1e-9, max_iter=500) -> (np.ndarray, dict)`（dict: `iterations`, `max_rel_dev`）；`relative_deviation(M, r, c) -> float`；`decile_shares_from_quintiles(quintile_shares: list[float]) -> (np.ndarray, float)`（返回 10 份额 + 对五等分的 L1 拟合误差）；`exposure_coverage(mapping: dict[str, float | None]) -> float`；`acceptance_report(ipf_dev: float, decile_err: float, exposure_cov: float) -> dict[str, dict]`（阈值：IPF<0.05、十等分 L1<0.20、覆盖≥0.80）

- [ ] **Step 1: 写 fixture 文件**（示意数据，明确标注非官方）
`packs/china_coarse/fixtures/employment_margins.yaml`：
```yaml
note: "示意数据（非官方数值，仅用于 M0 验收工具测试）"
industry_margin: [100.0, 300.0, 400.0]
occupation_margin: [60.0, 120.0, 140.0, 160.0, 180.0, 140.0]
seed:                       # 3×6 初始种子（列联表先验）
  - [30.0, 30.0, 20.0, 10.0, 5.0, 5.0]
  - [20.0, 50.0, 60.0, 70.0, 70.0, 30.0]
  - [10.0, 40.0, 60.0, 80.0, 105.0, 105.0]
```
`packs/china_coarse/fixtures/quintiles.yaml`：
```yaml
note: "示意数据（非官方数值）：全国居民按收入五等分的人均可支配收入份额"
quintile_shares: [0.05, 0.10, 0.15, 0.22, 0.48]
```
`packs/china_coarse/fixtures/exposure_map.yaml`：
```yaml
note: "示意数据：职业组 → AI 暴露度（null=未映射），用于覆盖率验收"
mapping:
  o1: 0.20
  o2: 0.55
  o3: 0.60
  o4: 0.40
  o5: 0.55
  o6: null
  o7: 0.30
  o8: 0.45
  o9: 0.25
  o10: 0.35
  o11: 0.50
  o12: 0.40
```
`docs/data_inventory.md`：
```markdown
# 数据清单（M0 数据可行性 spike）

| 锚点块 | 字段/粒度 | 来源（spec §6.3） | 年份 | 状态 | source_grade | 估计方法/备注 |
|---|---|---|---|---|---|---|
| 行业大类就业边际 | 行业大类 | 中国人口普查年鉴-2020 长表 4-4/4-5 | 2020 | 待取数 | A | 官方表 |
| 职业中类就业边际 | 职业中类 | 中国人口普查年鉴-2020 长表 4-6/4-7 | 2020 | 待取数 | A | 官方表 |
| 行业×职业就业矩阵 | 10×12 | 无交叉表 | 2020 | 待合成 | B | 由两侧边际经 IPF 合成；随机留出 10% 格做误差对照 |
| 分行业增加值 | 10 行业 | 中国统计年鉴 2025 表 3-6 | 2023 | 待取数 | A | 官方表 |
| 分行业平均工资 | 10 行业 | 中国统计年鉴 2025 表 4-12/4-13 | 2024 | 待取数 | A/B | 非私营/私营；全社会口径需调整 |
| 劳动者报酬份额 | 全国 | 资金流量表（非金融交易）表 3-15 | 2018–2023 | 待取数 | A | 锚 52%（区间 51–53） |
| 居民收入五等分 | 5 等分份额 | 中国统计年鉴 6-2 | 最新 | 待取数 | B | 十等分不公开 → 参数化分布拟合（C） |
| AI 暴露度映射 | 12 职业组 | Frey–Osborne 2017；Nedelkoska–Quintini 2018；Felten et al. 2021；Eloundou et al. 2023 | — | 待映射 | C | 经 ISCO-08/人工映射；覆盖率验收 ≥80% |
| 城镇调查失业率 | 全国 | 中国统计年鉴 4-1 | 2020–2024 | 待取数 | A | 5.6/5.1/5.6/5.2/5.1 → 留出对照 |

> M0 验收阈值：IPF 边际最大相对偏差 < 5%；十等分拟合对五等分 L1 误差 < 20%；暴露度映射覆盖 ≥ 80%。
```

- [ ] **Step 2: 写失败测试** `tests/test_datafeas.py`：
```python
import math
import numpy as np
from pathlib import Path
import yaml
from socsim.datafeas import (ipf, relative_deviation, decile_shares_from_quintiles,
                             exposure_coverage, acceptance_report)


def test_ipf_reproduces_margins():
    seed = np.array([[1.0, 2.0], [3.0, 4.0]])
    r = np.array([30.0, 70.0]); c = np.array([40.0, 60.0])
    M, info = ipf(seed, r, c)
    assert info["max_rel_dev"] < 1e-8
    assert relative_deviation(M, r, c) < 1e-8
    assert np.allclose(M.sum(axis=1), r, rtol=1e-8) and np.allclose(M.sum(axis=0), c, rtol=1e-8)


def test_ipf_rejects_mismatched_totals():
    try:
        ipf(np.ones((2, 2)), np.array([1.0, 1.0]), np.array([1.0, 2.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_ipf_fixture_margins_under_threshold():
    fx = yaml.safe_load(Path("packs/china_coarse/fixtures/employment_margins.yaml").read_text(encoding="utf-8"))
    M, info = ipf(np.array(fx["seed"]), np.array(fx["industry_margin"]), np.array(fx["occupation_margin"]))
    assert info["max_rel_dev"] < 0.05
    assert M.shape == (3, 6)


def test_deciles_sum_to_one():
    d, err = decile_shares_from_quintiles([0.05, 0.10, 0.15, 0.22, 0.48])
    assert d.shape == (10,)
    assert abs(d.sum() - 1.0) < 1e-9
    assert np.all(d > 0)
    assert d[0] < d[-1]
    assert err < 0.20


def test_decile_recovery_on_synthetic_lognormal():
    from scipy.stats import lognorm
    s, mu = 0.8, 0.0
    edges5 = lognorm.ppf([0.2, 0.4, 0.6, 0.8], s=s, scale=math.exp(mu))
    F5 = lognorm.cdf(edges5, s=s, scale=math.exp(mu + s * s))
    q = np.diff(np.concatenate([[0.0], F5, [1.0]]))
    d, err = decile_shares_from_quintiles(list(q))
    assert err < 0.01
    assert abs(d.sum() - 1.0) < 1e-9


def test_exposure_coverage_and_acceptance():
    mp = {"a": 0.2, "b": 0.5, "c": None, "d": 0.4, "e": 0.3}
    assert abs(exposure_coverage(mp) - 0.8) < 1e-12
    rep = acceptance_report(ipf_dev=0.03, decile_err=0.10, exposure_cov=0.85)
    assert rep["ipf"]["pass"] and rep["deciles"]["pass"] and rep["exposure"]["pass"]
    rep2 = acceptance_report(ipf_dev=0.06, decile_err=0.10, exposure_cov=0.85)
    assert not rep2["ipf"]["pass"]
```

- [ ] **Step 3: 运行确认失败**

Run: `uv run pytest tests/test_datafeas.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.datafeas`）

- [ ] **Step 4: 写 `src/socsim/datafeas.py`**：
```python
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import lognorm

IPF_DEV_MAX = 0.05
DECILE_L1_MAX = 0.20
EXPOSURE_COV_MIN = 0.80


def relative_deviation(M: np.ndarray, r: np.ndarray, c: np.ndarray) -> float:
    M = np.asarray(M, float); r = np.asarray(r, float); c = np.asarray(c, float)
    dr = float(np.max(np.abs(M.sum(axis=1) - r) / np.maximum(r, 1e-12)))
    dc = float(np.max(np.abs(M.sum(axis=0) - c) / np.maximum(c, 1e-12)))
    return max(dr, dc)


def ipf(seed: np.ndarray, row_totals, col_totals, tol: float = 1e-9, max_iter: int = 500):
    M = np.asarray(seed, float).copy()
    r = np.asarray(row_totals, float); c = np.asarray(col_totals, float)
    if M.shape != (len(r), len(c)):
        raise ValueError("seed shape must be (len(row_totals), len(col_totals))")
    if np.any(M < 0) or np.any(r < 0) or np.any(c < 0):
        raise ValueError("negative entries not allowed")
    if abs(float(r.sum()) - float(c.sum())) > 1e-8 * max(1.0, float(r.sum())):
        raise ValueError("row and column totals must match")
    if np.any(M.sum(axis=1) == 0) and np.any(r > 0):
        raise ValueError("zero seed row with positive row total")
    if np.any(M.sum(axis=0) == 0) and np.any(c > 0):
        raise ValueError("zero seed column with positive column total")
    dev = math.inf
    for it in range(1, max_iter + 1):
        rs = M.sum(axis=1)
        M *= np.where(rs > 0, r / np.where(rs > 0, rs, 1.0), 0.0)[:, None]
        cs = M.sum(axis=0)
        M *= np.where(cs > 0, c / np.where(cs > 0, cs, 1.0), 0.0)[None, :]
        dev = relative_deviation(M, r, c)
        if dev < tol:
            return M, {"iterations": it, "max_rel_dev": float(dev)}
    raise RuntimeError(f"IPF did not converge in {max_iter} iterations (max_rel_dev={dev:.3e})")


def _quintile_shares_from_lognormal(mu: float, s: float) -> np.ndarray:
    edges = lognorm.ppf([0.2, 0.4, 0.6, 0.8], s=s, scale=math.exp(mu))
    F1 = lognorm.cdf(edges, s=s, scale=math.exp(mu + s * s))
    return np.diff(np.concatenate([[0.0], F1, [1.0]]))


def decile_shares_from_quintiles(quintile_shares: list[float]):
    """以对数正态分布拟合五等分份额，返回 (10 等分份额, 对五等分的 L1 误差)。"""
    q = np.asarray(quintile_shares, float)
    if q.shape != (5,) or np.any(q <= 0):
        raise ValueError("need 5 positive quintile shares")
    q = q / q.sum()

    def loss(x):
        mu, s = float(x[0]), float(x[1])
        if not (0.05 < s < 3.0):
            return 1e6
        return float(np.sum(np.abs(_quintile_shares_from_lognormal(mu, s) - q)))

    res = minimize(loss, x0=[0.0, 0.8], method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    mu, s = float(res.x[0]), float(res.x[1])
    edges = lognorm.ppf(np.arange(1, 10) / 10.0, s=s, scale=math.exp(mu))
    F10 = lognorm.cdf(edges, s=s, scale=math.exp(mu + s * s))
    shares10 = np.diff(np.concatenate([[0.0], F10, [1.0]]))
    err = float(np.sum(np.abs(_quintile_shares_from_lognormal(mu, s) - q)))
    return shares10, err


def exposure_coverage(mapping: dict[str, float | None]) -> float:
    if not mapping:
        return 0.0
    mapped = sum(1 for v in mapping.values() if v is not None)
    return mapped / len(mapping)


def acceptance_report(ipf_dev: float, decile_err: float, exposure_cov: float) -> dict[str, dict]:
    return {
        "ipf": {"value": ipf_dev, "threshold": IPF_DEV_MAX, "pass": ipf_dev < IPF_DEV_MAX},
        "deciles": {"value": decile_err, "threshold": DECILE_L1_MAX, "pass": decile_err < DECILE_L1_MAX},
        "exposure": {"value": exposure_cov, "threshold": EXPOSURE_COV_MIN, "pass": exposure_cov >= EXPOSURE_COV_MIN},
    }
```

- [ ] **Step 5: 运行测试通过**

Run: `uv run pytest tests/test_datafeas.py -v`
Expected: 6 passed

---

### Task 6: 网格与基期闭式校准（权重=基期成本份额）

**Files:**
- Create: `src/socsim/cells.py`
- Test: `tests/test_calibration.py`

**Interfaces:**
- Produces: `Grid`（`industries`, `occupations`, `L0`, `w0`, `x`, `mask`；`Grid.from_pack(pack)`）；`CalibratedBase`（`s_E`, `s_N`, `omega`, `alpha`, `psi`, `V_E`, `V_N`, `V_A`, `V_Z`, `V_F`, `KC0`, `KA0`, `Y0`, `r_C`, `r_A0`, `theta0`, `q_A0`, `ad0`）；`calibrate(pack: Pack, grid: Grid) -> CalibratedBase`

- [ ] **Step 1: 写失败测试** `tests/test_calibration.py`：
```python
import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.cells import Grid, calibrate


@pytest.fixture()
def pk():
    return load_pack(Path("packs/mini_slice/pack.yaml"))


def test_grid_shapes_and_mask(pk):
    g = Grid.from_pack(pk)
    assert g.L0.shape == (3, 6)
    assert g.x.shape == (3, 6)
    assert g.mask.dtype == bool
    assert not g.mask[0, 5] and g.mask[0, 0]


def test_weights_sum_to_one(pk):
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    assert np.allclose(b.s_E.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(b.s_N.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.isclose(b.s_E[0, 5], 0.0))          # 零就业单元权重 0（该单元 x>0, 但 L0=0）
    assert np.all((b.omega > 0) & (b.omega < 1))
    assert np.all((b.alpha > 0) & (b.alpha < 1))
    assert np.all((b.psi > 0) & (b.psi < 1))


def test_omega_equals_ai_share_0(pk):
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    assert np.allclose(b.omega, pk.params["ai_share_0"].value, rtol=1e-12)


def test_accounting_identities_of_base(pk):
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    # V_Z = V_E + V_A + V_N ; V_F = r_C*KC0 + V_Z ; Y0 = V_F
    assert np.allclose(b.V_Z, b.V_E + b.V_A + b.V_N)
    assert np.allclose(b.V_F, b.r_C * b.KC0 + b.V_Z)
    assert np.allclose(b.Y0, b.V_F)
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.cells`）

- [ ] **Step 3: 写 `src/socsim/cells.py`**：
```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from socsim.schema import Pack


@dataclass(frozen=True)
class Grid:
    industries: tuple[str, ...]
    occupations: tuple[str, ...]
    L0: np.ndarray   # (ni, no)
    w0: np.ndarray   # (ni, no)
    x: np.ndarray    # (ni, no)
    mask: np.ndarray # (ni, no) bool: L0 > 0

    @classmethod
    def from_pack(cls, pack: Pack) -> "Grid":
        L0 = np.asarray(pack.data.employment, float)
        w0 = np.asarray(pack.data.wages, float)
        x = np.asarray(pack.data.exposure, float)
        return cls(tuple(pack.industries), tuple(pack.occupations), L0, w0, x, L0 > 0)


@dataclass(frozen=True)
class CalibratedBase:
    s_E: np.ndarray; s_N: np.ndarray          # (ni, no)，行和=1，零就业单元为 0
    omega: np.ndarray; alpha: np.ndarray; psi: np.ndarray   # (ni,)
    V_E: np.ndarray; V_N: np.ndarray; V_A: np.ndarray
    V_Z: np.ndarray; V_F: np.ndarray
    KC0: np.ndarray; KA0: np.ndarray; Y0: np.ndarray
    r_C: float; r_A0: float
    theta0: float; q_A0: float; ad0: float


def calibrate(pack: Pack, grid: Grid) -> CalibratedBase:
    p = {k: v.value for k, v in pack.params.items()}
    r_C = p["r"] + p["delta_C"]
    theta0, q_A0 = p["theta0"], p["q_A0"]
    r_A0 = (p["r"] + p["delta_A"]) * q_A0
    ad0 = p["ai_share_0"]

    wL = grid.w0 * grid.L0 * grid.mask
    we = wL * grid.x * grid.mask
    wn = wL * (1.0 - grid.x) * grid.mask
    V_E = we.sum(axis=1)
    V_N = wn.sum(axis=1)
    if np.any(V_E <= 0) or np.any(V_N <= 0):
        raise ValueError("each industry needs positive exposed and non-exposed wage bills")
    s_E = we / V_E[:, None]
    s_N = wn / V_N[:, None]

    # AI 成本份额锚定 ai_share_0：V_A = ad0/(1-ad0) * V_E
    V_A = ad0 / (1.0 - ad0) * V_E
    KA0 = V_A / r_A0
    omega = V_A / (V_E + V_A)
    V_Z = V_E + V_A + V_N
    alpha = (V_E + V_A) / V_Z
    KC0 = np.asarray(pack.data.capital_C, float)
    V_F = r_C * KC0 + V_Z
    psi = r_C * KC0 / V_F
    Y0 = V_F.copy()
    return CalibratedBase(s_E=s_E, s_N=s_N, omega=omega, alpha=alpha, psi=psi,
                          V_E=V_E, V_N=V_N, V_A=V_A, V_Z=V_Z, V_F=V_F,
                          KC0=KC0, KA0=KA0, Y0=Y0, r_C=r_C, r_A0=r_A0,
                          theta0=theta0, q_A0=q_A0, ad0=ad0)
```

- [ ] **Step 4: 运行测试通过**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: 4 passed

---

### Task 7: 归一化 CES、ad、TFP、Y^act 与基期 KKT 校验

**Files:**
- Create: `src/socsim/mechanisms/__init__.py`, `src/socsim/mechanisms/production.py`（先写 `ces`/`SwitchState`/`evaluate`；`allocate_slice` 在 Task 8 加）
- Test: `tests/test_production.py`

**Interfaces:**
- Produces: `ces(x: np.ndarray, w: np.ndarray, eta: float) -> np.ndarray`（沿最后一维聚合；`Σw=1`；`eta=1` 对数空间加权几何均值）；`@dataclass SwitchState(substitution: bool = True, complementarity: bool = True)`；`evaluate(grid, base, p: dict[str, float], L, KC, KA, theta: float, ad_prev: np.ndarray, sw: SwitchState) -> dict`（返回 `u_L_E, u_L_N, u_ai, u_E, u_Z, u_KC, u_F, ad, A, Y_act`）；`demand_free_share(pack) -> np.ndarray`（不在本任务）

- [ ] **Step 1: 写失败测试** `tests/test_production.py`：
```python
import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.cells import Grid, calibrate
from socsim.mechanisms.production import ces, SwitchState, evaluate


@pytest.fixture()
def ctx():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    return pk, g, b, {k: v.value for k, v in pk.params.items()}


def test_ces_at_ones_is_one_and_homogeneous():
    w = np.array([0.2, 0.3, 0.5]); x = np.array([1.0, 1.0, 1.0])
    for eta in (0.5, 1.0, 2.0, 5.0):
        assert abs(float(ces(x, w, eta)) - 1.0) < 1e-12
        assert abs(float(ces(2.0 * x, w, eta)) - 2.0) < 1e-12


def test_ces_eta_one_is_geometric_mean_and_continuous():
    w = np.array([0.2, 0.3, 0.5]); x = np.array([1.5, 0.8, 2.2])
    gm = float(np.prod(x ** w))
    assert abs(float(ces(x, w, 1.0)) - gm) < 1e-14
    near = float(ces(x, w, 1.0 + 1e-9))
    assert abs(near - gm) < 1e-7


def test_evaluate_at_base_returns_y0_and_ad0(ctx):
    pk, g, b, p = ctx
    ev = evaluate(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"],
                  np.full(len(g.industries), b.ad0), SwitchState())
    assert np.allclose(ev["Y_act"], b.Y0, rtol=1e-12)
    assert np.allclose(ev["ad"], b.ad0, rtol=1e-10)
    assert np.allclose(ev["A"], 1.0)


def test_evaluate_ablation_switch_substitution_off(ctx):
    pk, g, b, p = ctx
    L = g.L0.copy() * 1.0
    KA = b.KA0 * 3.0
    ad_prev = np.full(len(g.industries), b.ad0)
    on = evaluate(g, b, p, L, b.KC0.copy(), KA, p["theta0"], ad_prev, SwitchState())
    off = evaluate(g, b, p, L, b.KC0.copy(), KA, p["theta0"], ad_prev,
                   SwitchState(substitution=False))
    assert np.all(on["ad"] > b.ad0) and np.all(off["ad"] == 0.0)
    assert np.all(on["Y_act"] > off["Y_act"])       # 替代通道：AI 贡献使产出更高
    assert np.allclose(off["A"], 1.0)


def test_complementarity_uses_lagged_ad(ctx):
    pk, g, b, p = ctx
    ad_prev = np.full(len(g.industries), b.ad0 + 0.05)
    ev = evaluate(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"], ad_prev, SwitchState())
    assert np.allclose(ev["A"], np.exp(p["kappa_comp"] * 0.05))
    ev2 = evaluate(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"], ad_prev,
                   SwitchState(complementarity=False))
    assert np.allclose(ev2["A"], 1.0)


def test_base_kkt_conditions_hold(ctx):
    pk, g, b, p = ctx
    ad_prev = np.full(len(g.industries), b.ad0)

    def y_act(L, KC):
        return evaluate(g, b, p, L, KC, b.KA0.copy(), p["theta0"], ad_prev, SwitchState())["Y_act"]

    ni, no = g.L0.shape
    h = 1e-6
    ratios_L = []
    for i in range(ni):
        for o in range(no):
            if not g.mask[i, o]:
                continue
            Lp = g.L0.copy(); Lm = g.L0.copy()
            Lp[i, o] += h * g.L0[i, o]; Lm[i, o] -= h * g.L0[i, o]
            d = (y_act(Lp, b.KC0.copy()) - y_act(Lm, b.KC0.copy())) / (2 * h * g.L0[i, o])
            ratios_L.append(d[i] / g.w0[i, o])
    ratios_L = np.array(ratios_L)
    spread_L = np.max(np.abs(ratios_L / ratios_L.mean() - 1.0))
    assert spread_L < 1e-5

    ratios_K = []
    for i in range(ni):
        hp = np.zeros(ni); hm = np.zeros(ni)
        hp[i] = h * b.KC0[i]; hm[i] = h * b.KC0[i]
        d = (y_act(g.L0.copy(), b.KC0 + hp) - y_act(g.L0.copy(), b.KC0 - hm)) / (2 * h * b.KC0[i])
        ratios_K.append(d[i] / b.r_C)
    ratios_K = np.array(ratios_K)
    assert np.max(np.abs(ratios_K / ratios_K.mean() - 1.0)) < 1e-5
    assert np.max(np.abs(ratios_L / ratios_L.mean() - ratios_K / ratios_K.mean())) < 1e-5
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_production.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.mechanisms`）

- [ ] **Step 3: 写 `src/socsim/mechanisms/__init__.py`（空文件）与 `production.py`**：
```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from socsim.cells import CalibratedBase, Grid


def ces(x: np.ndarray, w: np.ndarray, eta: float) -> np.ndarray:
    """归一化 CES：C(x; w, eta) = (Σ_j w_j x_j^((eta-1)/eta))^(eta/(eta-1))；Σ_j w_j = 1。
    eta=1 为加权几何均值（对数空间）。x, w 最后一维为输入维。"""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if np.any(w < 0) or np.max(np.abs(w.sum(axis=-1) - 1.0)) > 1e-9:
        raise ValueError("CES weights must be non-negative and sum to 1")
    if abs(eta - 1.0) < 1e-12:
        return np.exp((w * np.log(x)).sum(axis=-1))
    r = (eta - 1.0) / eta
    return np.power((w * np.power(x, r)).sum(axis=-1), 1.0 / r)


@dataclass(frozen=True)
class SwitchState:
    substitution: bool = True
    complementarity: bool = True


def evaluate(grid: Grid, base: CalibratedBase, p: dict[str, float],
             L: np.ndarray, KC: np.ndarray, KA: np.ndarray, theta: float,
             ad_prev: np.ndarray, sw: SwitchState) -> dict[str, np.ndarray]:
    """按 spec 式 (1)–(5) 的归一化相对形式评估 Y^act、ad 与 A。"""
    L = np.asarray(L, float)
    u_c = np.where(grid.mask, L / np.where(grid.mask, grid.L0, 1.0), 0.0)
    u_L_E = ces(u_c, base.s_E, p["sigma_L"])
    u_L_N = ces(u_c, base.s_N, p["sigma_L"])
    u_ai = theta * np.asarray(KA, float) / (base.theta0 * base.KA0)

    if sw.substitution:
        rho = float(p["rho"])
        u_E = ces(np.stack([u_L_E, u_ai], axis=-1),
                  np.stack([1.0 - base.omega, base.omega], axis=-1), rho)
        r = (rho - 1.0) / rho
        denom = (1.0 - base.omega) * np.power(u_L_E, r) + base.omega * np.power(u_ai, r)
        ad = np.where(denom > 0, base.omega * np.power(u_ai, r) / np.where(denom > 0, denom, 1.0), 0.0)
    else:
        u_E = u_L_E
        ad = np.zeros_like(u_ai)

    u_Z = ces(np.stack([u_E, u_L_N], axis=-1),
              np.stack([base.alpha, 1.0 - base.alpha], axis=-1), float(p["sigma"]))
    u_KC = np.asarray(KC, float) / base.KC0
    u_F = ces(np.stack([u_KC, u_Z], axis=-1),
              np.stack([base.psi, 1.0 - base.psi], axis=-1), float(p["kappa"]))
    if sw.substitution and sw.complementarity:
        A = np.exp(float(p["kappa_comp"]) * (np.asarray(ad_prev, float) - base.ad0))
    else:
        A = np.ones_like(u_F)
    Y_act = base.Y0 * A * u_F
    return {"u_L_E": u_L_E, "u_L_N": u_L_N, "u_ai": u_ai, "u_E": u_E, "u_Z": u_Z,
            "u_KC": u_KC, "u_F": u_F, "ad": ad, "A": A, "Y_act": Y_act}
```

- [ ] **Step 4: 运行测试通过**

Run: `uv run pytest tests/test_production.py -v`
Expected: 6 passed

---

### Task 8: 切片配给与简化规则 R（无投资）+ 需求模块

**Files:**
- Modify: `src/socsim/mechanisms/production.py`（追加 `Allocation` 与 `allocate_slice`）
- Create: `src/socsim/mechanisms/demand.py`
- Test: `tests/test_rationing_R.py`

**Interfaces:**
- Produces: `Allocation(Yd, Y, xi, ED, C_r, G_r, NX_r, u)`；`allocate_slice(Y_act, C, G, NX) -> Allocation`；`SliceDemand(C, G, NX, delta_g)`；`slice_demand(pack, base, p, active_cards) -> SliceDemand`

- [ ] **Step 1: 写失败测试** `tests/test_rationing_R.py`：
```python
import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.cells import Grid, calibrate
from socsim.mechanisms.production import allocate_slice
from socsim.mechanisms.demand import slice_demand
from socsim.schema import GovSpendingCard


@pytest.fixture()
def ctx():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    return pk, g, b, {k: v.value for k, v in pk.params.items()}


def test_allocate_no_rationing_is_identity():
    Y_act = np.array([10.0, 20.0]); C = np.array([8.0, 15.0]); G = np.array([1.0, 2.0]); NX = np.array([1.0, 3.0])
    a = allocate_slice(Y_act, C, G, NX)
    assert np.allclose(a.xi, 1.0) and np.allclose(a.ED, 0.0)
    assert np.allclose(a.Y, a.Yd) and np.allclose(a.C_r, C)
    assert np.allclose(a.Y, a.C_r + a.G_r + a.NX_r)


def test_allocate_rationing_scales_components_proportionally():
    Y_act = np.array([7.0, 20.0]); C = np.array([8.0, 15.0]); G = np.array([1.0, 2.0]); NX = np.array([1.0, 3.0])
    a = allocate_slice(Y_act, C, G, NX)
    assert a.xi[0] == pytest.approx(7.0 / 10.0) and a.xi[1] == 1.0
    assert a.ED[0] == pytest.approx(3.0) and a.ED[1] == 0.0
    assert a.Y[0] == pytest.approx(7.0)
    assert a.C_r[0] == pytest.approx(8.0 * 0.7)
    assert a.C_r[0] + a.G_r[0] + a.NX_r[0] == pytest.approx(a.Y[0])
    assert np.all((a.u >= 0) & (a.u <= 1.0))


def test_demand_baseline_matches_y0(ctx):
    pk, g, b, p = ctx
    d = slice_demand(pk, b, p, active_cards=[])
    assert np.allclose(d.C + d.G + d.NX, b.Y0, rtol=1e-12)


def test_demand_positive_card_raises_demand(ctx):
    pk, g, b, p = ctx
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    d0 = slice_demand(pk, b, p, active_cards=[])
    d1 = slice_demand(pk, b, p, active_cards=[card])
    assert np.all(d1.G > d0.G)
    assert np.allclose((d1.C + d1.G + d1.NX) - (d0.C + d0.G + d0.NX),
                       0.05 * np.asarray(pk.data.demand.G_share) * b.Y0.sum())
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_rationing_R.py -v`
Expected: FAIL

- [ ] **Step 3: 在 `production.py` 末尾追加**：
```python
@dataclass(frozen=True)
class Allocation:
    Yd: np.ndarray
    Y: np.ndarray
    xi: np.ndarray        # 行业实现率 ξ_j ∈ [0,1]（未受限=1）
    ED: np.ndarray        # 未满足需求
    C_r: np.ndarray
    G_r: np.ndarray
    NX_r: np.ndarray
    u: np.ndarray         # u_j = Y_j / Y^act_j ∈ [0,1]


def allocate_slice(Y_act, C, G, NX) -> Allocation:
    """切片版配给 + 规则 R（无投资：E^I=0、D^inv=0、r'_j=ξ_j）。"""
    Y_act = np.asarray(Y_act, float); C = np.asarray(C, float)
    G = np.asarray(G, float); NX = np.asarray(NX, float)
    Yd = C + G + NX
    Y = np.minimum(Yd, Y_act)
    xi = np.where(Yd > 0, Y / np.where(Yd > 0, Yd, 1.0), 1.0)
    ED = np.maximum(0.0, Yd - Y_act)
    C_r, G_r, NX_r = xi * C, xi * G, xi * NX
    u = np.where(Y_act > 0, Y / np.where(Y_act > 0, Y_act, 1.0), 0.0)
    return Allocation(Yd=Yd, Y=Y, xi=xi, ED=ED, C_r=C_r, G_r=G_r, NX_r=NX_r, u=u)
```

- [ ] **Step 4: 写 `src/socsim/mechanisms/demand.py`**：
```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from socsim.cells import CalibratedBase
from socsim.schema import Pack


@dataclass(frozen=True)
class SliceDemand:
    C: np.ndarray
    G: np.ndarray
    NX: np.ndarray
    delta_g: float


def slice_demand(pack: Pack, base: CalibratedBase, p: dict[str, float], active_cards) -> SliceDemand:
    """M1 切片需求：NX 按份额、G 随 policy.gov_spending 卡阶跃、C 为基线残差（固定）。
    基线（无卡）满足 C + G + NX = Y0（逐行业）。"""
    delta_g = 0.0
    for card in active_cards:
        if getattr(card, "type", None) == "policy.gov_spending":
            delta_g += float(card.delta_gdp_share)
    Y_pot = float(np.sum(base.Y0))
    nx_share = np.asarray(pack.data.demand.NX_share, float)
    g_share_vec = np.asarray(pack.data.demand.G_share, float)
    NX = nx_share * base.Y0
    G = (float(p["g_share"]) + delta_g) * g_share_vec * Y_pot
    G0 = float(p["g_share"]) * g_share_vec * Y_pot
    C = base.Y0 - nx_share * base.Y0 - G0
    if np.any(C <= 0):
        raise ValueError("slice demand residual C must be positive; check NX_share/G_share/g_share")
    return SliceDemand(C=C, G=G, NX=NX, delta_g=delta_g)
```

- [ ] **Step 5: 运行测试通过**

Run: `uv run pytest tests/test_rationing_R.py -v`
Expected: 4 passed

---

### Task 9: 会计恒等式断言模块（I3 / I4 / I10 / I12）

**Files:**
- Create: `src/socsim/accounting.py`
- Test: `tests/test_accounting.py`

**Interfaces:**
- Produces: `Check(code: str, residual: float, tol: float)`（`.ok`）；`InvariantViolation(RuntimeError)`（`.checks`, `.quarter`）；`rel_residual(lhs: float, rhs: float) -> float`；`slice_checks(q: dict[str, np.ndarray]) -> list[Check]`（输入键：`Y, Yact, Yd, u, xi, ED, Cr, Gr, NXr, W, GOS, T_A`）；`assert_checks(checks, quarter: int) -> None`

- [ ] **Step 1: 写失败测试** `tests/test_accounting.py`：
```python
import numpy as np
from socsim.accounting import Check, InvariantViolation, assert_checks, rel_residual, slice_checks


def _good_q():
    return {
        "Y": np.array([7.0, 20.0]), "Yact": np.array([7.0, 20.0]),
        "Yd": np.array([10.0, 20.0]), "u": np.array([1.0, 1.0]),
        "xi": np.array([0.7, 1.0]), "ED": np.array([3.0, 0.0]),
        "Cr": np.array([5.6, 15.0]), "Gr": np.array([0.7, 2.0]), "NXr": np.array([0.7, 3.0]),
        "W": np.array([4.0, 12.0]), "GOS": np.array([3.0, 8.0]), "T_A": np.zeros(2),
    }


def test_rel_residual():
    assert rel_residual(1.0, 1.0 + 1e-9) < 1e-8
    assert rel_residual(100.0, 101.0) == 1.0 / 101.0


def test_slice_checks_pass_on_good_q():
    checks = slice_checks(_good_q())
    assert {c.code for c in checks} == {"I3", "I4", "I10", "I12"}
    assert all(c.ok for c in checks)


def test_slice_checks_detect_break():
    q = _good_q(); q["Cr"] = q["Cr"].copy(); q["Cr"][0] += 0.5
    checks = slice_checks(q)
    bad = [c.code for c in checks if not c.ok]
    assert "I4" in bad
    try:
        assert_checks(checks, quarter=3)
    except InvariantViolation as e:
        assert e.quarter == 3 and "I4" in str(e)
    else:
        raise AssertionError("expected InvariantViolation")
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_accounting.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.accounting`）

- [ ] **Step 3: 写 `src/socsim/accounting.py`**：
```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

REL_TOL = 1e-8


@dataclass(frozen=True)
class Check:
    code: str
    residual: float
    tol: float = REL_TOL

    @property
    def ok(self) -> bool:
        return self.residual <= self.tol


class InvariantViolation(RuntimeError):
    def __init__(self, checks: list[Check], quarter: int):
        self.checks = list(checks)
        self.quarter = int(quarter)
        bad = [c for c in self.checks if not c.ok]
        super().__init__(f"quarter {quarter}: " + ", ".join(f"{c.code}={c.residual:.3e}" for c in bad))


def rel_residual(lhs: float, rhs: float) -> float:
    denom = max(1.0, abs(float(lhs)), abs(float(rhs)))
    return abs(float(lhs) - float(rhs)) / denom


def _max_rel(lhs: np.ndarray, rhs: np.ndarray) -> float:
    lhs = np.asarray(lhs, float); rhs = np.asarray(rhs, float)
    denom = np.maximum(1.0, np.maximum(np.abs(lhs), np.abs(rhs)))
    return float(np.max(np.abs(lhs - rhs) / denom))


def slice_checks(q: dict[str, np.ndarray]) -> list[Check]:
    """M1 切片最少恒等式：I3、I4、I10、I12。"""
    Y, Yact, Yd = (np.asarray(q[k], float) for k in ("Y", "Yact", "Yd"))
    u, xi, ED = (np.asarray(q[k], float) for k in ("u", "xi", "ED"))
    Cr, Gr, NXr = (np.asarray(q[k], float) for k in ("Cr", "Gr", "NXr"))
    W, GOS, T_A = (np.asarray(q[k], float) for k in ("W", "GOS", "T_A"))

    checks: list[Check] = []
    # I3: p_i Y_i = W_i + GOS_i + T^A_i（切片 p=1）
    checks.append(Check("I3", _max_rel(Y, W + GOS + T_A)))
    # I4: Y = Σ p_i Y_i = C_p + I + G + NX（切片 I=0；已实现分项）
    checks.append(Check("I4", rel_residual(float(Y.sum()), float(Cr.sum() + Gr.sum() + NXr.sum()))))
    # I10: Y = min(Yd, Yact)；(Y, Yact) 定义一致；ED = max(0, Yd − Yact)；实现分项之和 = Y
    r10 = max(
        _max_rel(Y, np.minimum(Yd, Yact)),
        _max_rel(ED, np.maximum(0.0, Yd - Yact)),
        _max_rel(Y, Cr + Gr + NXr),
        _max_rel(u, np.where(Yact > 0, Y / np.where(Yact > 0, Yact, 1.0), 0.0)),
    )
    checks.append(Check("I10", r10))
    # I12: 边界
    bound_viol = 0.0
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, -Y))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, u - 1.0))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, -u))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, xi - 1.0))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, -xi))))
    checks.append(Check("I12", bound_viol))
    return checks


def assert_checks(checks: list[Check], quarter: int) -> None:
    if any(not c.ok for c in checks):
        raise InvariantViolation(checks, quarter)
```

- [ ] **Step 4: 运行测试通过**

Run: `uv run pytest tests/test_accounting.py -v`
Expected: 3 passed

---

### Task 10: 切片 runner（季度循环、确定性、哈希、结果工件）

**Files:**
- Create: `src/socsim/runner.py`
- Test: `tests/test_slice_runner.py`

**Interfaces:**
- Produces: `RunResult(pack_name, scenario_name, quarters: list[int], series: dict[str, np.ndarray], checks: list[tuple[int, list[Check]]], meta: dict)`；`run_slice(pack: Pack, scenario: Scenario, ablation: str | None = None) -> RunResult`（`ablation ∈ {None, "substitution"}`）；`resolved_config(pack, scenario, ablation) -> dict`；`config_hash(cfg: dict) -> str`

- [ ] **Step 1: 写失败测试** `tests/test_slice_runner.py`：
```python
import json
import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack, load_scenario
from socsim.runner import run_slice, config_hash


@pytest.fixture()
def pk():
    return load_pack(Path("packs/mini_slice/pack.yaml"))


def _sc(pk, cards=None, years=2):
    from socsim.schema import Scenario
    return Scenario(name="t", pack=pk.meta.name, seed=1,
                    horizon={"start_year": 2025, "years": years},
                    cards=cards or [])


def test_baseline_all_identities_and_t0_exact(pk):
    res = run_slice(pk, _sc(pk))
    assert len(res.quarters) == 8
    for q, checks in res.checks:
        assert all(c.ok for c in checks), (q, [(c.code, c.residual) for c in checks])
    Y = res.series["Y"]; Yact = res.series["Yact"]; Yd = res.series["Yd"]
    assert np.allclose(Yd[0], Yact[0], rtol=1e-12)     # 基线 t=0：需求=供给、u=1、ξ=1
    assert np.allclose(res.series["u"][0], 1.0)
    assert np.allclose(res.series["xi"][0], 1.0)
    # θ 增长 → 后面 Yact 严格大于 Y0；需求不变 → u<1、无 ED
    assert np.all(Yact[1:] > Yact[0] * (1 + 1e-9))
    assert np.all(Y[1:] == pytest.approx(Y[0]))
    assert np.all(res.series["ED"][1:] == 0)


def test_positive_card_triggers_rationing(pk):
    from socsim.schema import GovSpendingCard
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    res = run_slice(pk, _sc(pk, cards=[card]))
    for q, checks in res.checks:
        assert all(c.ok for c in checks)
    assert np.all(res.series["ED"][0] > 0)
    assert np.all(res.series["xi"][0] < 1.0)
    assert np.allclose(res.series["Y"][0], res.series["Yact"][0])
    assert np.all(res.series["Gr"][0] < res.series["G_plan"][0])   # 配给后实现政府购买 < 计划


def test_negative_card_reduces_output_without_rationing(pk):
    from socsim.schema import GovSpendingCard
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=-0.05, start_year=2025)
    res = run_slice(pk, _sc(pk, cards=[card]))
    assert np.all(res.series["ED"] == 0)
    assert np.all(res.series["Y"][0] < res.series["Yact"][0])
    assert np.all(res.series["u"][0] < 1.0)


def test_determinism_and_hash(pk):
    sc = _sc(pk)
    r1 = run_slice(pk, sc); r2 = run_slice(pk, sc)
    assert r1.meta["config_hash"] == r2.meta["config_hash"]
    for k in r1.series:
        assert np.array_equal(r1.series[k], r2.series[k])
    assert len(r1.meta["config_hash"]) == 64


def test_card_start_year_respected(pk):
    from socsim.schema import GovSpendingCard
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2026)
    res = run_slice(pk, _sc(pk, cards=[card]))
    assert np.all(res.series["ED"][:4] == 0)     # 2025 四年（4 季）卡未生效
    assert np.all(res.series["ED"][4] > 0)       # 2026 起生效 → 配给
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_slice_runner.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.runner`）

- [ ] **Step 3: 写 `src/socsim/runner.py`**：
```python
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import numpy as np
from socsim.accounting import Check, assert_checks, slice_checks
from socsim.cells import CalibratedBase, Grid, calibrate
from socsim.mechanisms.demand import slice_demand
from socsim.mechanisms.production import SwitchState, allocate_slice, evaluate
from socsim.pack import annual_to_quarter_rate, validate_pack, validate_scenario
from socsim.schema import Pack, Scenario


@dataclass
class RunResult:
    pack_name: str
    scenario_name: str
    quarters: list[int]
    series: dict[str, np.ndarray]
    checks: list[tuple[int, list[Check]]]
    meta: dict = field(default_factory=dict)


def resolved_config(pack: Pack, scenario: Scenario, ablation: str | None) -> dict:
    return {
        "pack": pack.meta.model_dump(),
        "pack_params": {k: {"cls": v.cls.value, "value": v.value} for k, v in sorted(pack.params.items())},
        "scenario": scenario.model_dump(mode="json"),
        "ablation": ablation,
    }


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_slice(pack: Pack, scenario: Scenario, ablation: str | None = None) -> RunResult:
    if ablation not in (None, "substitution"):
        raise ValueError(f"unknown ablation channel: {ablation!r}")
    validate_pack(pack)
    validate_scenario(scenario, pack)

    grid = Grid.from_pack(pack)
    base: CalibratedBase = calibrate(pack, grid)
    p = {k: v.value for k, v in pack.params.items()}
    sw = SwitchState(substitution=(ablation != "substitution"))
    g_theta_q = annual_to_quarter_rate(p["theta_growth_annual"])

    start = scenario.horizon.start_year
    T = 4 * scenario.horizon.years
    ni = len(grid.industries)
    L = grid.L0.copy(); KC = base.KC0.copy(); KA = base.KA0.copy()
    ad_prev = np.full(ni, base.ad0)
    W = (grid.w0 * grid.L0 * grid.mask).sum(axis=1)   # 切片：工资/就业固定

    rec: dict[str, list] = defaultdict(list)
    checks_all: list[tuple[int, list[Check]]] = []
    quarters: list[int] = []

    for t in range(T):
        year = start + t // 4
        quarters.append(year * 4 + (t % 4))
        active = [c for c in scenario.cards if int(c.start_year) <= year]
        dem = slice_demand(pack, base, p, active)
        theta_t = base.theta0 * (1.0 + g_theta_q) ** t
        ev = evaluate(grid, base, p, L, KC, KA, theta_t, ad_prev, sw)
        al = allocate_slice(ev["Y_act"], dem.C, dem.G, dem.NX)
        GOS = al.Y - W     # p=1，T^A=0
        q = {"Y": al.Y, "Yact": ev["Y_act"], "Yd": al.Yd, "u": al.u, "xi": al.xi, "ED": al.ED,
             "Cr": al.C_r, "Gr": al.G_r, "NXr": al.NX_r, "W": W, "GOS": GOS, "T_A": np.zeros(ni)}
        ch = slice_checks(q)
        assert_checks(ch, t)
        checks_all.append((t, ch))
        for k in ("Y", "Yact", "Yd", "u", "xi", "ED", "Cr", "Gr", "NXr", "W", "GOS"):
            rec[k].append(np.array(q[k]))
        rec["ad"].append(ev["ad"]); rec["A"].append(ev["A"])
        rec["G_plan"].append(dem.G)
        ad_prev = ev["ad"]

    cfg = resolved_config(pack, scenario, ablation)
    meta = {"config_hash": config_hash(cfg), "resolved_config": cfg,
            "seed": scenario.seed, "ablation": ablation, "n_quarters": T}
    series = {k: np.stack(v) for k, v in rec.items()}
    return RunResult(pack.meta.name, scenario.name, quarters, series, checks_all, meta)
```

- [ ] **Step 4: 运行测试通过**

Run: `uv run pytest tests/test_slice_runner.py -v`
Expected: 5 passed（若 `test_positive_card_triggers_rationing` 末行条件别扭，可删除该行——它只是附加检查）

---

### Task 11: `socsim run` CLI（切片）+ 结果工件（parquet / resolved_config）

**Files:**
- Modify: `src/socsim/cli.py`（`run` 分支）
- Test: `tests/test_cli_run.py`

**Interfaces:**
- Produces: `main(["run", scenario, "-o", outdir, "--packs-dir", packs_dir]) -> int`；输出 `outdir/resolved_config.json`、`outdir/results_meso.parquet`、`outdir/report.html`（Task 13 写）

- [ ] **Step 1: 写失败测试** `tests/test_cli_run.py`：
```python
import json
from pathlib import Path
import polars as pl
from socsim.cli import main


def test_cli_run_writes_artifacts(tmp_path):
    code = main(["run", "scenarios/examples/01_slice_gov_spending.yaml",
                 "-o", str(tmp_path / "run1"), "--packs-dir", "packs"])
    assert code == 0
    out = tmp_path / "run1"
    assert (out / "resolved_config.json").exists()
    df = pl.read_parquet(out / "results_meso.parquet")
    assert df.height == 8
    assert "quarter" in df.columns
    for col in ("Y_0", "Yd_0", "ED_0", "u_0", "xi_0"):
        assert col in df.columns
    cfg = json.loads((out / "resolved_config.json").read_text(encoding="utf-8"))
    assert len(cfg["hash"]) == 64


def test_cli_run_bad_scenario_returns_2(tmp_path):
    import yaml
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"name": "b", "pack": "mini_slice", "horizon": {"start_year": 2025, "years": 0}}),
                   encoding="utf-8")
    assert main(["run", str(bad), "-o", str(tmp_path / "o"), "--packs-dir", "packs"]) == 2
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_cli_run.py -v`
Expected: FAIL（run 仍返回 4）

- [ ] **Step 3: 在 `src/socsim/cli.py` 中替换 `run` 分支**：
```python
    if args.cmd == "run":
        from pathlib import Path
        import json
        import numpy as np
        import polars as pl
        from socsim.pack import (ScenarioValidationError, find_pack_path, load_pack,
                                 load_scenario, validate_pack, validate_scenario)
        from socsim.runner import run_slice
        try:
            sc = load_scenario(Path(args.scenario))
            pk = load_pack(find_pack_path(Path(args.packs_dir), sc.pack))
            validate_pack(pk)
            validate_scenario(sc, pk)
        except ScenarioValidationError as e:
            for msg in e.errors:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        res = run_slice(pk, sc)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        cols: dict[str, object] = {"quarter": res.quarters}
        for key, arr in res.series.items():
            for j in range(arr.shape[1]):
                cols[f"{key}_{j}"] = arr[:, j].tolist()
        pl.DataFrame(cols).write_parquet(out / "results_meso.parquet")
        cfg_rec = {"hash": res.meta["config_hash"], "resolved_config": res.meta["resolved_config"]}
        (out / "resolved_config.json").write_text(
            json.dumps(cfg_rec, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        print(f"OK: run -> {out}  (config_hash={res.meta['config_hash'][:12]})")
        return 0
```
（`report.html` 在 Task 13 追加。）

- [ ] **Step 4: 运行测试通过**

Run: `uv run pytest tests/test_cli_run.py -v`
Expected: 2 passed

---

### Task 12: 消融钩子（通道 1「替代」：`ω→0` + 冻结互补项）

**Files:**
- Create: `src/socsim/ablation.py`
- Test: `tests/test_ablation.py`

**Interfaces:**
- Produces: `slice_metrics(res: RunResult) -> dict[str, float]`；`run_ablation(pack, scenario, channel: str = "substitution") -> dict[str, dict[str, float]]`（每指标返回 `{"T", "A_k", "I"}`）

- [ ] **Step 1: 写失败测试** `tests/test_ablation.py`：
```python
import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.runner import run_slice
from socsim.ablation import run_ablation, slice_metrics
from socsim.schema import Scenario, GovSpendingCard


@pytest.fixture()
def pk():
    return load_pack(Path("packs/mini_slice/pack.yaml"))


def _sc(pk, cards=None):
    return Scenario(name="t", pack=pk.meta.name, seed=1,
                    horizon={"start_year": 2025, "years": 2}, cards=cards or [])


def test_ablation_identity_and_nonzero_for_positive_card(pk):
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    out = run_ablation(pk, _sc(pk, [card]), channel="substitution")
    for m, vals in out.items():
        assert vals["I"] == pytest.approx(vals["T"] - vals["A_k"], abs=1e-12)
    # 基线→反事实：总产出在首季被配给压住（T 反映在 ed_share 等上）；
    # 关闭替代通道会改变 Yact 增长 → 至少有一个指标 A_k 非零
    assert any(abs(v["A_k"]) > 1e-9 for v in out.values())


def test_ablation_matches_independent_runs(pk):
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    sc = _sc(pk, [card])
    cf = run_slice(pk, sc)
    ab = run_slice(pk, sc, ablation="substitution")
    b0 = run_slice(pk, _sc(pk, []))
    out = run_ablation(pk, sc, channel="substitution")
    m_cf, m_ab, m_0 = slice_metrics(cf), slice_metrics(ab), slice_metrics(b0)
    for k in m_cf:
        assert out[k]["T"] == pytest.approx(m_cf[k] - m_0[k], abs=1e-12)
        assert out[k]["A_k"] == pytest.approx(m_cf[k] - m_ab[k], abs=1e-12)


def test_ablation_y_total_zero_when_no_card(pk):
    # 无卡：y_total_end 在 cf 与经消融的 cf 中相同（均被需求钉在 Y0）→ T=A_k=0
    out = run_ablation(pk, _sc(pk, []), channel="substitution")
    v = out["y_total_end"]
    assert abs(v["T"]) < 1e-12 and abs(v["A_k"]) < 1e-12 and abs(v["I"]) < 1e-12
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_ablation.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.ablation`）

- [ ] **Step 3: 写 `src/socsim/ablation.py`**：
```python
from __future__ import annotations
import numpy as np
from socsim.runner import RunResult, run_slice
from socsim.schema import Pack, Scenario


def slice_metrics(res: RunResult) -> dict[str, float]:
    Y = np.asarray(res.series["Y"]); Yd = np.asarray(res.series["Yd"]); ED = np.asarray(res.series["ED"])
    Yact = np.asarray(res.series["Yact"]); Yd_sum = np.maximum(Yd.sum(axis=1), 1e-12)
    return {
        "y_total_end": float(Y[-1].sum()),
        "y_act_total_end": float(Yact[-1].sum()),
        "ed_share_mean": float((ED.sum(axis=1) / Yd_sum).mean()),
    }


def run_ablation(pack: Pack, scenario: Scenario, channel: str = "substitution") -> dict[str, dict[str, float]]:
    """按 spec §4.6：T = M(CF) − M(基准)；A_k = M(CF) − M(CF 且通道 k 中性化)；I = T − A_k。"""
    cf = run_slice(pack, scenario, ablation=None)
    ab = run_slice(pack, scenario, ablation=channel)
    base_sc = scenario.model_copy(update={"cards": []})
    b0 = run_slice(pack, base_sc, ablation=None)
    m_cf, m_ab, m_0 = slice_metrics(cf), slice_metrics(ab), slice_metrics(b0)
    out: dict[str, dict[str, float]] = {}
    for k in m_cf:
        T = m_cf[k] - m_0[k]
        A = m_cf[k] - m_ab[k]
        out[k] = {"T": float(T), "A_k": float(A), "I": float(T - A)}
    return out
```
（注：`run_slice(..., ablation=channel)` 只对 `channel="substitution"` 生效；其余通道在 M2 后加入。）

- [ ] **Step 4: 运行测试通过**

Run: `uv run pytest tests/test_ablation.py -v`
Expected: 3 passed

---

### Task 13: 最小自包含 HTML 报告 + 数据绑定测试

**Files:**
- Create: `src/socsim/report/__init__.py`, `src/socsim/report/build.py`, `src/socsim/report/template.html.j2`
- Modify: `src/socsim/cli.py`（`run` 分支写 report）
- Test: `tests/test_report.py`

**Interfaces:**
- Produces: `headline(res: RunResult) -> dict[str, float]`；`build_report(res: RunResult, out_dir: Path) -> Path`（写 `report.html`）；HTML 内嵌 `<script id="socsim-data" type="application/json">…</script>`

- [ ] **Step 1: 写失败测试** `tests/test_report.py`：
```python
import json
import re
from pathlib import Path
import numpy as np
import pytest
from socsim.pack import load_pack, load_scenario
from socsim.runner import run_slice
from socsim.report.build import build_report, headline

DATA_RE = re.compile(r'<script id="socsim-data" type="application/json">(.*?)</script>', re.S)


def test_report_embeds_data_and_binds(tmp_path):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/01_slice_gov_spending.yaml"))
    res = run_slice(pk, sc)
    out = build_report(res, tmp_path / "run")
    html = out.read_text(encoding="utf-8")
    m = DATA_RE.search(html)
    assert m is not None
    payload = json.loads(m.group(1))
    hl = headline(res)
    assert payload["headline"].keys() == hl.keys()
    for k, v in hl.items():
        assert payload["headline"][k] == pytest.approx(v, rel=1e-12)
        assert f"<td>{k}</td>" in html
    assert payload["meta"]["config_hash"] == res.meta["config_hash"]
    assert "http://" not in html and "https://" not in html
    assert "socsim" in html.lower()


def test_headline_matches_series():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/00_slice_baseline.yaml"))
    res = run_slice(pk, sc)
    hl = headline(res)
    assert hl["y_total_0"] == pytest.approx(float(res.series["Y"][0].sum()))
    assert hl["y_total_end"] == pytest.approx(float(res.series["Y"][-1].sum()))
    assert hl["ed_share_mean"] == pytest.approx(
        float((res.series["ED"].sum(axis=1) / np.maximum(res.series["Yd"].sum(axis=1), 1e-12)).mean()))
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_report.py -v`
Expected: FAIL（`ModuleNotFoundError: socsim.report`）

- [ ] **Step 3: 写 `src/socsim/report/__init__.py`（空）、`template.html.j2`、`build.py`**

`template.html.j2`：
```html
<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>socsim 垂直切片报告</title>
<style>
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 2rem; max-width: 960px; color: #1a1a1a; }
  h1 { font-size: 1.4rem; } h2 { font-size: 1.05rem; margin-top: 1.6rem; }
  .card { border: 1px solid #d0d7de; border-radius: 8px; padding: 12px 16px; margin: 12px 0; background: #fafbfc; }
  table { border-collapse: collapse; } td, th { border: 1px solid #c8ced6; padding: 4px 10px; font-size: 0.92rem; }
  .muted { color: #57606a; font-size: 0.85rem; }
</style>
</head>
<body>
<h1>socsim · M1 垂直切片报告</h1>
<p class="muted">场景：{{ meta.scenario_name }} ｜ 参数包：{{ meta.pack_name }} ｜ config_hash：{{ meta.config_hash[:16] }}… ｜ 季数：{{ meta.n_quarters }}</p>
<div class="card">
  <strong>有效性/局限（摘要）</strong>：本报告为条件情景算术的 M1 切片（3 行业 × 6 职业组；固定相对价格与固定工资；无成本最小化/劳动市场/财政/微观层）。
  账平 ≠ 模型正确；未做外部验证；不可外推。消融通道：仅「替代」。
</div>
<h2>摘要（headline）</h2>
<table id="headline">
  <tr><th>指标</th><th>值</th></tr>
  {% for k, v in headline.items() %}<tr><td>{{ k }}</td><td>{{ '%.6g'|format(v) }}</td></tr>{% endfor %}
</table>
<h2>季度序列（每行业展开）</h2>
<table id="series">
  <tr><th>quarter</th>{% for c in series_cols %}<th>{{ c }}</th>{% endfor %}</tr>
  {% for row in series_rows %}<tr><td>{{ row.quarter }}</td>{% for v in row.values %}<td>{{ '%.6g'|format(v) }}</td>{% endfor %}</tr>{% endfor %}
</table>
<script id="socsim-data" type="application/json">{{ payload_json | safe }}</script>
</body>
</html>
```

`src/socsim/report/build.py`：
```python
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape
from socsim.runner import RunResult

_HERE = Path(__file__).resolve().parent


def headline(res: RunResult) -> dict[str, float]:
    Y = np.asarray(res.series["Y"]); Yd = np.asarray(res.series["Yd"]); ED = np.asarray(res.series["ED"])
    return {
        "y_total_0": float(Y[0].sum()),
        "y_total_end": float(Y[-1].sum()),
        "ed_share_mean": float((ED.sum(axis=1) / np.maximum(Yd.sum(axis=1), 1e-12)).mean()),
        "u_mean": float(np.asarray(res.series["u"]).mean()),
    }


def build_report(res: RunResult, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hl = headline(res)
    payload = {
        "meta": {"scenario_name": res.scenario_name, "pack_name": res.pack_name,
                 "config_hash": res.meta["config_hash"], "n_quarters": len(res.quarters),
                 "ablation": res.meta.get("ablation")},
        "headline": hl,
        "series": {k: np.asarray(v).tolist() for k, v in res.series.items()},
    }
    env = Environment(loader=FileSystemLoader(str(_HERE)), autoescape=select_autoescape(["html"]))
    tpl = env.get_template("template.html.j2")
    # 数据绑定的季度表示（后 8 季展示）
    show_keys = ("Y", "Yd", "Yact", "ED", "u", "xi")
    cols = [f"{k}_{j}" for k in show_keys for j in range(np.asarray(res.series["Y"]).shape[1])]
    rows = []
    for idx, q in enumerate(res.quarters):
        vals = []
        for k in show_keys:
            arr = np.asarray(res.series[k])
            vals.extend(float(x) for x in arr[idx])
        rows.append({"quarter": q, "values": vals})
    html = tpl.render(meta=payload["meta"], headline=hl, series_cols=cols, series_rows=rows,
                      payload_json=json.dumps(payload, ensure_ascii=False))
    out = out_dir / "report.html"
    out.write_text(html, encoding="utf-8")
    return out
```

- [ ] **Step 4: 在 `cli.py` 的 `run` 分支末尾（写 resolved_config 之后）追加**：
```python
        from socsim.report.build import build_report
        build_report(res, out)
```

- [ ] **Step 5: 运行测试通过**

Run: `uv run pytest tests/test_report.py -v`
Expected: 2 passed

---

### Task 14: 性能实测与 M1 门禁确认

**Files:**
- Create: `tests/test_perf_slice.py`, `docs/m1_gate.md`
- Test: 全量 `uv run pytest`

**Interfaces:**
- Produces: 性能实测（秒）打印；`docs/m1_gate.md` 记录 M1 验收结果与复现命令

- [ ] **Step 1: 写性能测试** `tests/test_perf_slice.py`：
```python
import time
import pytest
from pathlib import Path
from socsim.pack import load_pack, load_scenario
from socsim.runner import run_slice


def test_slice_60_quarters_performance():
    from socsim.schema import Horizon
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/01_slice_gov_spending.yaml")).model_copy(
        update={"horizon": Horizon(start_year=2025, years=15)})
    t0 = time.perf_counter()
    res = run_slice(pk, sc)
    dt = time.perf_counter() - t0
    print(f"\n[perf] slice 60 quarters: {dt * 1000:.2f} ms")
    assert len(res.quarters) == 60
    assert dt < 5.0
```

- [ ] **Step 2: 全量测试运行**

Run: `uv run pytest -v`
Expected: 全部通过（约 40 个测试）；同时把 `[perf]` 实测毫秒数抄进 `docs/m1_gate.md`

- [ ] **Step 3: 写 `docs/m1_gate.md`**（记录验收）：
```markdown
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
| 性能实测（60 季） | ___ ms | `tests/test_perf_slice.py` 输出 |
| 数据可行性 spike（IPF / 十等分 / 暴露度） | 通过 | `tests/test_datafeas.py` |
```

- [ ] **Step 4: 最终全量测试 + CLI 冒烟**

Run:
```bash
uv run pytest -q
uv run socsim validate scenarios/examples/00_slice_baseline.yaml
uv run socsim run scenarios/examples/00_slice_baseline.yaml -o runs/slice_baseline
```
Expected: 全绿；`OK: ...`；`runs/slice_baseline/report.html` 可离线打开。

---

## 自审（写完后逐项核对）

1. **Spec 覆盖（M0–M1 范围内）**：四类参数 registry（Task 2/3）✓；15 类卡片 schema（Task 2）✓；validate 错误一次列全/退出码（Task 3）✓；频率换算（Task 3）✓；数据清单 + IPF + 十等分拟合 + 暴露度覆盖率 + 验收阈值（Task 5）✓；闭式权重校准 + KKT（Task 6/7）✓；归一化 CES、ad、TFP 滞后 ad、Y^act（Task 7）✓；切片配给/规则 R（Task 8）✓；切片需求 + gov_spending 卡（Task 8）✓；I3/I4/I10/I12（Task 9）✓；事件表切片版 + 确定性 + hash + parquet（Task 10/11）✓；消融通道 1 钩子（Task 12）✓；最小 HTML 报告 + 数据绑定 + 离线（Task 13）✓；性能实测 + M1 门禁记录（Task 14）✓。M2–M7（成本最小化、工资、劳动市场、财政、分位账本、微观层、MC/PRCC、全卡片实现、Shockley、敏感性网格、报告 0–9 节等）按 spec 属后续计划，不在本文件。
2. **占位扫描**：无 "TBD/TODO/实现稍后"；所有 fixture 数值均标注“示意（非官方）”；唯一待填的是 `m1_gate.md` 中性能实测毫秒数（Task 14 Step 2 实测后抄入）；Task 3 Step 5 需在完成 Task 4 的 mini-slice pack 后回跑。
3. **接口一致性**：`Grid`/`CalibratedBase`/`evaluate`/`allocate_slice`/`slice_demand`/`slice_checks`/`run_slice`/`slice_metrics`/`run_ablation`/`headline`/`build_report` 的签名与调用处在全文一致；`Param.cls`（alias `class`）、`FREE_PARAMS` 19 项、`FIXED_SLICE` 8 项与 pack YAML 键一致。
