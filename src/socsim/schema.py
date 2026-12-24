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
# M2 中观内核所需的固定标量参数（向量/矩阵放 PackData，来源见 SOURCES.md）
FIXED_M2: tuple[str, ...] = (
    "u_ref", "g_w", "g_pop_annual", "q_A_decline_annual", "s_bar", "ret", "nx_share", "B0_over_Y",
    "alpha_m", "lambda_LF", "s_max", "kappa_s_E", "kappa_s_I", "kappa_up", "b_ubi",
    "g_nonrigid_share", "pension_cuttable_share", "cost_per_participant_quarter",
    "theta_adult", "pen_t", "elig_share", "cov_ub_0", "rep_0", "w_min_0",
)
N_DECILES = 10
IMPLEMENTED_CARDS: frozenset[str] = frozenset({"policy.gov_spending"})  # M1 切片引擎
ALL_CARDS: frozenset[str] = frozenset({
    "tech.ai_progress", "tech.exposure", "tech.new_tasks", "tech.complementarity",
    "policy.ubi", "policy.robot_tax", "policy.retraining", "policy.workweek_cap",
    "policy.minimum_wage", "policy.income_tax", "policy.consumption_tax",
    "policy.unemployment_benefit", "policy.gov_spending", "policy.financing",
    "policy.capital_redistribution",
})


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
    schema_version: int = 1


class PackDemand(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    NX_share: list[float]    # NX_i = NX_share_i * Y0_i
    G_share: list[float]     # sum=1；G_i = g_share * G_share_i * sum(Y0)；C 为基础残差（切片需求中导出）

    @model_validator(mode="after")
    def _gsum(self) -> "PackDemand":
        if abs(sum(self.G_share) - 1.0) > 1e-6:
            raise ValueError("G_share must sum to 1")
        return self


class PackConsumption(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    beta: list[float]
    gamma: list[float]


class PackInvestment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    B_I: list[list[float]]


class PackTax(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    t_w: list[float]
    omega_CPI: list[float]
    tau_c: list[float] | None = None


class PackDeciles(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sigma_W: list[float]
    sigma_adult: list[float]
    sigma_pen: list[float]
    sigma_ub: list[float]
    omega_K: list[float]
    omega_B: list[float]
    g_s: list[float]


class PackDemography(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    pop_0: float
    pop_growth_annual: float = 0.0
    lfpr_base: float
    nlf_band: list[float]
    sigma_I_age: list[float]


class PackIO(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    A: list[list[float]]  # 中间投入系数：行 i 为投入行业，列 j 为产出行业


class PackOwnership(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    state: list[float]
    private: list[float]
    foreign: list[float]


class PackRealism(BaseModel):
    """M2.5 现实主义层：二元经济/家庭、工资—生产率、投资/财政/资源/人口约束。

    只有带此块的 pack 才启用；旧 pack 保持原 M2 行为不变。数值均为 C 级社会
    科学一般先验，不是对任何 1922 年后历史结果的拟合。
    """
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    # 二元部门：小农家庭部门（初始生产/劳动从正式网格中拆出）
    peasant_industry: str = "农业与林业"
    peasant_occupation: str = "农业劳动者"
    peasant_output_0: float = Field(gt=0.0)
    peasant_labor_0: float = Field(gt=0.0)
    peasant_land_alpha: float = Field(default=0.30, ge=0.0, le=0.8)
    peasant_market_share_0: float = Field(default=0.25, ge=0.0, le=1.0)
    # 城市化/市场化提高小农销售份额（固定相对价格模型下不使用价格弹性）
    peasant_market_integration_gain: float = Field(default=0.20, ge=0.0, le=0.6)
    peasant_tfp_growth_initial_annual: float = Field(default=0.015, ge=0.0, le=0.15)
    peasant_tfp_growth_floor_annual: float = Field(default=0.002, ge=0.0, le=0.15)
    peasant_tfp_growth_decay_years: float = Field(default=60.0, gt=0.0)
    peasant_income_weights: list[float]
    peasant_absorption_mult: float = Field(default=1.25, ge=1.0, le=2.0)
    min_peasant_labor_share: float = Field(default=0.05, ge=0.0, le=0.5)
    # 残余小农吸收缓冲（占初始小农劳动力比例）：低于残余阈值后不再允许净回流
    peasant_absorption_buffer: float = Field(default=0.10, ge=0.0, le=0.5)
    max_lfpr: float = Field(default=0.88, ge=0.3, le=0.98)
    migration_cost: float = Field(default=0.15, ge=0.0, le=1.0)
    migration_search_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    max_hiring_rate_quarter: float = Field(default=0.02, gt=0.0, le=0.2)
    friction_sep_rate: float = Field(default=0.012, ge=0.0, le=0.1)
    # 每季最多招聘失业池的比例（<1 时产生自然失业/匹配摩擦；默认 1 = 原行为）
    max_unemployment_hiring_rate: float = Field(default=1.0, gt=0.02, le=1.0)
    # 工资—生产率—分配冲突（formal_wage_share_0 为建包期锚点，不参与运行时方程）
    formal_wage_share_0: float = Field(default=0.50, ge=0.05, le=0.95)
    labor_share_target: float = Field(default=0.55, ge=0.50, le=0.65)
    # 内生分配目标：工业化/城市化提升劳动者议价力（刘易斯转折），失业上升则压低
    # （马克思“产业后备军”）；默认 0 保持纯外生目标基线。
    share_target_urban_gain: float = Field(default=0.0, ge=0.0, le=0.2)
    share_target_unemployment_sensitivity: float = Field(default=0.0, ge=0.0, le=2.0)
    min_profit_share: float = Field(default=0.10, ge=0.0, le=0.5)
    wage_beta_u: float = Field(default=0.12, ge=0.0, le=1.0)
    wage_share_feedback: float = Field(default=0.8, ge=0.0, le=3.0)
    wage_kappa_up: float = Field(default=0.35, gt=0.0, le=1.0)
    wage_kappa_down: float = Field(default=0.25, gt=0.0, le=1.0)
    wage_prod_smoothing: float = Field(default=0.20, gt=0.0, le=1.0)
    # 技术/人口/资源
    tfp_growth_initial_annual: float = Field(default=0.02, ge=0.0, le=0.15)
    tfp_growth_floor_annual: float = Field(default=0.004, ge=0.0, le=0.15)
    tfp_growth_decay_years: float = Field(default=70.0, gt=0.0)
    theta_growth_initial_annual: float = Field(default=0.01, ge=0.0, le=0.15)
    theta_growth_floor_annual: float = Field(default=0.002, ge=0.0, le=0.15)
    theta_growth_decay_years: float = Field(default=80.0, gt=0.0)
    pop_growth_initial_annual: float = Field(default=0.015, ge=-0.05, le=0.10)
    pop_growth_floor_annual: float = Field(default=0.001, ge=-0.05, le=0.10)
    pop_growth_decay_years: float = Field(default=60.0, gt=0.0)
    # >0 时改用收入驱动的内生人口转型（收入越高，人口增速越接近下限）；0 = 原时间路径
    pop_growth_income_response: float = Field(default=0.0, ge=0.0, le=3.0)
    resource_stock_quarters: float = Field(default=400.0, gt=1.0)
    resource_intensity: list[float]
    resource_scarcity_elasticity: float = Field(default=0.08, ge=0.0, le=1.0)
    resource_efficiency_gain_annual: float = Field(default=0.02, ge=0.0, le=0.15)
    # 可选随机冲击（默认 0 = 确定性基线；由 scenario.seed 驱动，不读取任何历史数据）
    tfp_shock_sigma_annual: float = Field(default=0.0, ge=0.0, le=0.15)
    tfp_shock_persistence: float = Field(default=0.80, ge=0.0, le=0.98)
    investment_shock_sigma_annual: float = Field(default=0.0, ge=0.0, le=0.20)
    investment_shock_persistence: float = Field(default=0.65, ge=0.0, le=0.98)
    # 可选简单开放经济：出口/进口份额（基期均占 GDP 份额；相等时基期净出口为 0）
    export_share_0: float = Field(default=0.0, ge=0.0, le=0.5)
    import_share_0: float = Field(default=0.0, ge=0.0, le=0.5)
    world_growth_annual: float = Field(default=0.02, ge=-0.05, le=0.10)
    world_trade_shock_sigma_annual: float = Field(default=0.0, ge=0.0, le=0.20)
    world_trade_shock_persistence: float = Field(default=0.70, ge=0.0, le=0.98)
    # 投资/财政
    investment_adjust_speed: float = Field(default=0.08, gt=0.0, le=1.0)
    # 利润—投资（Goodwin/Kalecki）渠道：利润份额低 → 投资减少；默认 0 关闭
    investment_profit_sensitivity: float = Field(default=0.0, ge=0.0, le=2.0)
    profit_share_target: float = Field(default=0.50, ge=0.1, le=0.9)
    max_investment_share: float = Field(default=0.45, gt=0.0, le=1.0)
    capacity_expansion_cap: float = Field(default=0.12, ge=0.0, le=0.5)
    fiscal_g_stabilizer: float = Field(default=0.35, ge=0.0, le=2.0)
    fiscal_debt_target: float = Field(default=0.60, ge=0.0, le=2.0)
    fiscal_debt_feedback: float = Field(default=0.04, ge=0.0, le=2.0)
    max_deficit_ratio: float = Field(default=0.10, ge=0.0, le=0.5)
    # 消费/家庭
    household_credit_limit: float = Field(default=0.20, ge=0.0, le=2.0)
    # M2.7 家庭资产负债表：初始家庭债务/GDP、家庭债务上限（相对年化可支配收入 4·Ydisp）
    household_debt_0_to_gdp: float = Field(default=0.0, ge=0.0, le=2.0)
    household_debt_limit_ratio: float = Field(default=0.60, ge=0.0, le=2.0)
    # M2.8 家庭金融资产（储蓄存款/对银行体系债权）：初始资产/GDP、资产利率占市场利率 r 的比例、
    # 生命周期财富年消费率、repressed-inflation 资产侵蚀系数（每季 = 系数 × max(0,总需求/总供给−1)）。
    # 家庭储蓄倾向：None = 沿用 1922 基期标定的固定 s_d（M2.7 行为）；数值 = 向该目标储蓄率
    # 按 transition_years 指数过渡（1922 年初始为负储蓄/ subsistence dissaving）。
    household_assets_0_to_gdp: float = Field(default=0.0, ge=0.0, le=5.0)
    household_asset_interest_share: float = Field(default=0.0, ge=0.0, le=1.0)
    household_wealth_consumption_rate_annual: float = Field(default=0.0, ge=0.0, le=0.25)
    household_asset_erosion_coef: float = Field(default=0.0, ge=0.0, le=1.0)
    household_saving_rate_target: float | None = Field(default=None, ge=-0.5, le=0.6)
    household_saving_rate_transition_years: float = Field(default=15.0, gt=0.1)


class PackData(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    employment: list[list[float]]
    wages: list[list[float]]
    exposure: list[list[float]]
    capital_C: list[float]
    demand: PackDemand
    # M2 中观内核数据（可选：旧 M1 pack 可缺省；run_meso 会要求齐全）
    consumption: PackConsumption | None = None
    investment: PackInvestment | None = None
    tax: PackTax | None = None
    deciles: PackDeciles | None = None
    demography: PackDemography | None = None
    skill_distance: list[list[float]] | None = None
    markup: list[float] | None = None
    industry_growth: list[float] | None = None
    # 理论 v0.2（C 级占位可在 pack 中缺省）
    io: PackIO | None = None
    ownership: PackOwnership | None = None
    # M2.5 现实主义层（可选；只有带此块的 pack 启用）
    realism: PackRealism | None = None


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

        def _sum1(vals: list[float], what: str) -> None:
            if any(v < 0 for v in vals) or abs(sum(vals) - 1.0) > 1e-6:
                raise ValueError(f"{what} must be non-negative and sum to 1")

        if d.consumption is not None:
            if len(d.consumption.beta) != ni or len(d.consumption.gamma) != ni:
                raise ValueError(f"consumption.beta/gamma length must equal {ni}")
            _sum1(d.consumption.beta, "consumption.beta")
            if any(v < 0 for v in d.consumption.gamma):
                raise ValueError("consumption.gamma must be >= 0")
        if d.investment is not None:
            b = d.investment.B_I
            if len(b) != ni or any(len(row) != ni for row in b):
                raise ValueError(f"investment.B_I must be {ni}x{ni}")
            if any(v < 0 for row in b for v in row):
                raise ValueError("investment.B_I must be >= 0")
            for j in range(ni):
                if abs(sum(b[i][j] for i in range(ni)) - 1.0) > 1e-6:
                    raise ValueError("investment.B_I columns must sum to 1")
        if d.tax is not None:
            if len(d.tax.t_w) != N_DECILES:
                raise ValueError(f"tax.t_w length must equal {N_DECILES}")
            if any(not (0.0 <= v <= 1.0) for v in d.tax.t_w):
                raise ValueError("tax.t_w must be in [0, 1]")
            if len(d.tax.omega_CPI) != ni:
                raise ValueError(f"tax.omega_CPI length must equal {ni}")
            _sum1(d.tax.omega_CPI, "tax.omega_CPI")
            if d.tax.tau_c is not None:
                if len(d.tax.tau_c) != ni:
                    raise ValueError(f"tax.tau_c length must equal {ni}")
                if any(not (0.0 <= v <= 1.0) for v in d.tax.tau_c):
                    raise ValueError("tax.tau_c must be in [0, 1]")
        if d.deciles is not None:
            dec = d.deciles
            for name in ("sigma_W", "sigma_adult", "sigma_pen", "sigma_ub", "omega_K", "omega_B", "g_s"):
                vals = getattr(dec, name)
                if len(vals) != N_DECILES:
                    raise ValueError(f"deciles.{name} length must equal {N_DECILES}")
                if any(v < 0 for v in vals):
                    raise ValueError(f"deciles.{name} must be >= 0")
            for name in ("sigma_W", "sigma_adult", "sigma_pen", "sigma_ub", "omega_K", "omega_B"):
                _sum1(getattr(dec, name), f"deciles.{name}")
            if abs(sum(dec.g_s) / N_DECILES - 1.0) > 1e-6:
                raise ValueError("deciles.g_s must have mean 1")
        if d.demography is not None:
            dem = d.demography
            if dem.pop_0 <= 0:
                raise ValueError("demography.pop_0 must be > 0")
            if not (0.0 < dem.lfpr_base < 1.0):
                raise ValueError("demography.lfpr_base must be in (0, 1)")
            if len(dem.nlf_band) == 0 or len(dem.nlf_band) != len(dem.sigma_I_age):
                raise ValueError("demography.nlf_band and sigma_I_age must be non-empty and same length")
            _sum1(dem.nlf_band, "demography.nlf_band")
            _sum1(dem.sigma_I_age, "demography.sigma_I_age")
        if d.skill_distance is not None:
            s = d.skill_distance
            if len(s) != no or any(len(row) != no for row in s):
                raise ValueError(f"skill_distance must be {no}x{no}")
            if any(not (0.0 <= v <= 1.0) for row in s for v in row):
                raise ValueError("skill_distance entries must be in [0, 1]")
        for name, vals, check_nonneg in (("markup", d.markup, True), ("industry_growth", d.industry_growth, False)):
            if vals is not None:
                if len(vals) != ni:
                    raise ValueError(f"{name} length must equal {ni}")
                if check_nonneg and any(v < 0 for v in vals):
                    raise ValueError(f"{name} must be >= 0")
        if d.io is not None:
            a = d.io.A
            if len(a) != ni or any(len(row) != ni for row in a):
                raise ValueError(f"io.A must be {ni}x{ni}")
            if any(v < 0 for row in a for v in row):
                raise ValueError("io.A must be >= 0")
            if any(abs(sum(a[i][j] for i in range(ni))) >= 1.0 for j in range(ni)):
                raise ValueError("io.A column sums must be < 1 (productive)")
        if d.ownership is not None:
            for name in ("state", "private", "foreign"):
                vals = getattr(d.ownership, name)
                if len(vals) != ni:
                    raise ValueError(f"ownership.{name} length must equal {ni}")
                if any(v < 0 for v in vals):
                    raise ValueError(f"ownership.{name} must be >= 0")
            for j in range(ni):
                if abs(d.ownership.state[j] + d.ownership.private[j] + d.ownership.foreign[j] - 1.0) > 1e-6:
                    raise ValueError("ownership shares per industry must sum to 1")
        if d.realism is not None:
            r = d.realism
            if r.peasant_industry not in self.industries:
                raise ValueError("realism.peasant_industry must be in industries")
            if r.peasant_occupation not in self.occupations:
                raise ValueError("realism.peasant_occupation must be in occupations")
            if len(r.peasant_income_weights) != N_DECILES:
                raise ValueError(f"realism.peasant_income_weights length must equal {N_DECILES}")
            _sum1(r.peasant_income_weights, "realism.peasant_income_weights")
            if len(r.resource_intensity) != ni:
                raise ValueError(f"realism.resource_intensity length must equal {ni}")
            if any(v < 0 for v in r.resource_intensity):
                raise ValueError("realism.resource_intensity must be >= 0")
            pi = self.industries.index(r.peasant_industry)
            po = self.occupations.index(r.peasant_occupation)
            if d.employment[pi][po] > 1e-9:
                raise ValueError("realism: formal grid must exclude the peasant cell (employment == 0)")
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
    years: int = Field(ge=1, le=200)  # 200 年仅用于长程历史独立推演（M2.5–M2.7）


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
