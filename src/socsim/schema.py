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
    "h_base",
)
IMPLEMENTED_CARDS: frozenset[str] = frozenset({"policy.gov_spending"})


class Param(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)
    cls: ParamClass = Field(alias="class")
    value: float
    low: float | None = None
    high: float | None = None
    dist: Literal["uniform", "triangular", "normal", "fixed"] = "fixed"
    frequency: Frequency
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
    theory_commitment: str | None = None


class PackDemand(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    NX_share: list[float]    # NX_i = NX_share_i * Y0_i
    G_share: list[float]     # sum=1；G_i = g_share * G_share_i * sum(Y0)；C 为基础残差（切片需求中导出）

    @model_validator(mode="after")
    def _gsum(self) -> "PackDemand":
        if abs(sum(self.G_share) - 1.0) > 1e-6:
            raise ValueError("G_share must sum to 1")
        return self


class PackData(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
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

class ImplementationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    realization_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    lag_quarters: int = Field(default=0, ge=0, le=8)


class _Card(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start_year: int
    note: str = ""
    implementation: ImplementationSpec | None = None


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
