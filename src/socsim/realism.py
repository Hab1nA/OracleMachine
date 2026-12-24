"""M2.5–M2.8 中观现实主义层（可选，由 pack.data.realism 启用）。

在 M2 网格内核之上加入：
- 二元经济：正式部门网格 + 小农家庭部门（土地约束、自给消费/市场销售、劳动力迁移）；
- 工资—生产率—分配冲突：工资随劳动生产率趋势、正式失业 gap、劳动份额目标（M2.6 按基期
  份额对齐，避免被稀释）、城市化/产业后备军内生目标；
- 劳动市场：正式/小农部门流量、失业与吸收、匹配与技能距离；
- 需求结构（M2.6）：Engel 一致的 LES 边际预算份额、政府支出构成先验（不再等于增加值份额）；
- 投资：基于平滑预期产出与容量上限的资本存量调整；M2.7 启用利润—投资（Kalecki/Goodwin）渠道；
- 家庭资产负债表（M2.7/M2.8）：家庭债务存量、利息、偿还与信贷上限；家庭金融资产存量
  （储蓄/银行债权，按存款利率计息并由企业 NOS 支付）、净金融资产 F=A−D 闭合；
- 财政：逆周期政府购买 + 债务/GDP 反馈 + 支出上限；
- 技术/人口/资源：TFP/技术能力/人口增长递减路径，资源存量与稀缺约束；
- 合理性门禁 `plausibility_gates`（空/缺键/NaN 严格判失败）。

所有参数均为 C 级一般社会科学先验/历史锚点；不读取任何 1922 年后的历史观测。
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, replace
import numpy as np

from socsim.accounting import Check, InvariantViolation, rel_residual
from socsim.cells import Grid, calibrate
from socsim.mechanisms.cost import solve_labor_demand, solve_long_run
from socsim.mechanisms.production import SwitchState, evaluate_meso
from socsim.meso import _les_demand, _waterfill
from socsim.meso_policy import build_policy_paths
from socsim.pack import annual_to_quarter_rate, validate_pack, validate_scenario
from socsim.runner import RunResult, config_hash, resolved_config
from socsim.schema import Pack, PackRealism, Scenario


@dataclass
class RealismState:
    L: np.ndarray
    w: np.ndarray
    KC: np.ndarray
    KA: np.ndarray
    p: np.ndarray
    ad_prev: np.ndarray
    alpha: np.ndarray
    B: float
    Ydisp_prev: np.ndarray
    Pop: float
    P: float                 # 小农家庭劳动力（万人）
    U: float                 # 正式部门公开失业（万人）
    NLF: float
    U_o: np.ndarray
    T_stock: float
    T_band: np.ndarray
    w_bar_prev: float
    w_trend: float
    prod_smooth: float
    labor_share_prev: float
    u_formal_prev: float
    Y_f_prev: np.ndarray
    Y_demand_prev: np.ndarray
    Y_expect: np.ndarray
    Y_total_prev_val: float
    R_stock: float
    tau_c_prev: np.ndarray
    sep_backlog: np.ndarray
    fiscal_mult_prev: float
    deficit_ratio_prev: float
    t_w_eff_prev: np.ndarray
    household_debt: float    # 家庭部门未偿债务（亿元，实际量）
    interest_h_d_prev: np.ndarray  # 上期已扣除的家庭债务利息（分位，用于避免重复扣息）
    household_assets: float  # 家庭部门金融资产（储蓄/银行债权，亿元，实际量）
    interest_a_d_prev: np.ndarray  # 上期计入的家庭资产利息（分位，用于避免重复计息）


def _annual_growth_path(start_annual: float, floor_annual: float, decay_years: float, T: int) -> np.ndarray:
    """返回 T 个季度的年化增长率路径（按年衰减，季度采样）。"""
    years = np.arange(T) / 4.0
    return floor_annual + (start_annual - floor_annual) * np.exp(-years / max(decay_years, 1e-9))


def _quarter_growth(annual_rate: float) -> float:
    return (1.0 + float(annual_rate)) ** 0.25 - 1.0


def _ar1_path(rng: np.random.Generator, sigma_annual: float, rho: float, T: int) -> np.ndarray:
    z = np.zeros(T)
    if sigma_annual <= 0.0 or T <= 0:
        return z
    eps = rng.normal(0.0, sigma_annual / 2.0, T)  # 年化波动率 → 季度创新波动率
    for t in range(1, T):
        z[t] = rho * z[t - 1] + eps[t]
    z[0] = 0.0
    return z


def _initial_state_realism(pack: Pack, scenario: Scenario):
    if pack.data.realism is None:
        raise ValueError("realism layer requires pack.data.realism")
    d = pack.data
    rb: PackRealism = d.realism
    grid = Grid.from_pack(pack)
    base = calibrate(pack, grid)
    # 1922 年不存在 AI/自动化资本：把 AI 因子权重置零，避免极小的 AI 基期份额
    # 在长期通过嵌套 CES 的“劳动—AI 替代”演化为无人工厂 / 劳动份额崩塌。
    base = replace(base, omega=np.zeros_like(base.omega), ad0=0.0)
    p = {k: v.value for k, v in pack.params.items()}
    ni, no = len(pack.industries), len(pack.occupations)
    T = 4 * scenario.horizon.years
    pol = build_policy_paths(pack, scenario)
    pi = pack.industries.index(rb.peasant_industry)
    po = pack.occupations.index(rb.peasant_occupation)

    # ---- 基期正式部门
    Y0_f = base.Y0.copy()
    Y_f0_sum = float(Y0_f.sum())
    E_f0 = float(grid.L0.sum())
    if E_f0 <= 0 or Y_f0_sum <= 0:
        raise ValueError("realism: formal sector is empty")
    P0 = float(rb.peasant_labor_0)
    Yp0 = float(rb.peasant_output_0)
    total_Y0 = Y_f0_sum + Yp0
    if abs(total_Y0 - float(p["theta0"]) * 0) < 0:  # no-op; keep explicit
        pass

    # ---- 初始人口/劳动
    Pop0 = float(d.demography.pop_0)
    u_ref = float(p["u_ref"])
    U0 = float(u_ref / max(1.0 - u_ref, 1e-12) * E_f0)
    NLF0 = Pop0 - E_f0 - P0 - U0
    if NLF0 < -1e-6:
        raise ValueError(f"realism: initial Pop too small for E+P+U: NLF0={NLF0}")
    NLF0 = max(0.0, NLF0)
    U_o0 = U0 * (grid.L0.sum(axis=0) / max(E_f0, 1e-12))
    w_bar0 = float((grid.w0 * grid.L0).sum() / max(E_f0, 1e-12))
    w_trend0 = w_bar0
    prod0 = float(Y_f0_sum / max(E_f0, 1e-12))
    W0_total = float((grid.w0 * grid.L0).sum())
    labor_share0 = W0_total / max(Y_f0_sum, 1e-12)
    if abs(labor_share0 - float(rb.formal_wage_share_0)) > 0.05:
        raise ValueError(
            f"realism: 基期正式劳动份额 {labor_share0:.3f} 与 pack 锚 "
            f"{rb.formal_wage_share_0:.3f} 差异超过 0.05，拒绝静默忽略")
    u_formal0 = U0 / max(E_f0 + U0, 1e-12)

    # ---- 基期资本/技术
    KA0 = base.KA0.copy()
    KC0 = base.KC0.copy()
    ad_prev = np.zeros(ni)
    alpha = base.alpha.copy()
    r = float(p["r"])
    delta_C = float(p["delta_C"])
    delta_A = float(p["delta_A"])
    qA0 = float(p["q_A0"])
    theta0 = float(p["theta0"])

    # ---- 基期小农/市场闭合
    s_mkt0 = float(rb.peasant_market_share_0)
    Qm0 = s_mkt0 * Yp0
    C_own0 = Yp0 - Qm0
    G_share = np.asarray(d.demand.G_share, float)
    g_share = float(p["g_share"])
    G0 = g_share * total_Y0 * G_share
    DEP0 = delta_C * KC0 + delta_A * qA0 * KA0
    NOS0 = float(Y0_f.sum() - W0_total - DEP0.sum())
    B0 = float(p["B0_over_Y"]) * total_Y0

    sigma_W = np.asarray(d.deciles.sigma_W, float)
    sigma_adult = np.asarray(d.deciles.sigma_adult, float)
    sigma_pen = np.asarray(d.deciles.sigma_pen, float)
    sigma_ub = np.asarray(d.deciles.sigma_ub, float)
    omega_K = np.asarray(d.deciles.omega_K, float)
    omega_B = np.asarray(d.deciles.omega_B, float)
    g_s = np.asarray(d.deciles.g_s, float)
    peasant_w = np.asarray(rb.peasant_income_weights, float)
    t_w = np.asarray(d.tax.t_w, float)
    gamma = np.asarray(d.consumption.gamma, float)
    beta = np.asarray(d.consumption.beta, float)
    tau_c0 = np.asarray(d.tax.tau_c if d.tax.tau_c is not None else np.zeros(ni), float)
    ret_eff = float(p["ret"])

    Tr_pen0 = float(p["pen_t"]) * float(p["elig_share"]) * Pop0
    Tr_ub0 = float(p["cov_ub_0"]) * float(p["rep_0"]) * w_bar0 * U0
    Tr_total0 = Tr_pen0 + Tr_ub0
    Yp_cash0 = Qm0  # p_ag=1 基期
    # 正式部门 GOS 与折旧：注意 GOS 是价值增加值的资本收入部分；NOS 为净营业盈余
    # 基期正式部门 W 已按 50% 锚定；GOS0 = Y0_f - W0 - T_A0(0)
    GOS0 = Y0_f - W0_total

    # 基期财政标定：直接税倍率使 Def0=0；有效储蓄率使市场 LES 消费 = C0_market
    # C0_market 来自 pack：Y0_f + Qm0 e_ag - G0 - DEP0（含小农市场销售）
    C0_market = Y0_f - G0 - DEP0
    C0_market[pi] += Qm0
    if np.any(C0_market <= 0):
        raise ValueError(f"realism: non-positive base market consumption: {C0_market}")
    C0_market_sum = float(C0_market.sum())

    b_ratio0 = B0 / max(total_Y0, 1e-12)
    fiscal_mult0 = float(np.clip(1.0 + rb.fiscal_debt_feedback * (b_ratio0 - rb.fiscal_debt_target), 0.5, 2.0))

    def _ledger_raw(tax_scale: float):
        tw = np.clip(t_w * tax_scale, 0.0, 1.0)
        W_d = sigma_W * W0_total
        Yp_d = peasant_w * Yp_cash0
        div_d = omega_K * (1.0 - ret_eff) * NOS0
        interest_d = omega_B * r * B0
        Tr_d = sigma_pen * Tr_pen0 + sigma_ub * Tr_ub0
        taxable = W_d + Yp_d + div_d + interest_d + Tr_d
        T_direct_d = tw * taxable
        Ydisp = taxable - T_direct_d
        T_tc = float(np.sum(tau_c0 * C0_market))
        Def = float(G0.sum()) + Tr_total0 + r * B0 - float(T_direct_d.sum()) - T_tc
        return Ydisp, Def

    def _solve_tax_scale() -> float:
        d0 = _ledger_raw(0.0)[1]; d4 = _ledger_raw(4.0)[1]
        if d0 >= 0.0 >= d4:
            lo, hi = 0.0, 4.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if _ledger_raw(mid)[1] > 0.0:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        return 0.0 if d0 < 0.0 else 4.0

    tax_scale = _solve_tax_scale()
    Ydisp_raw, _ = _ledger_raw(tax_scale)

    def _cons_market(sbar: float) -> float:
        sd = np.clip(sbar * g_s, -0.999, 0.999)
        return float(_les_demand(Ydisp_raw, np.ones(ni), np.zeros(ni), gamma, beta, sd).sum())

    c_low, c_high = _cons_market(-1.0), _cons_market(0.95)
    if c_high <= C0_market_sum <= c_low:
        lo, hi = -1.0, 0.95
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _cons_market(mid) > C0_market_sum:
                lo = mid
            else:
                hi = mid
        sbar_eff = 0.5 * (lo + hi)
    else:
        sbar_eff = 0.95 if c_high > C0_market_sum else -1.0
        factor = C0_market_sum / max(_cons_market(sbar_eff), 1e-12)
        Ydisp_raw = Ydisp_raw * factor
    s_d = np.clip(sbar_eff * g_s, -0.999, 0.999)
    sbar0 = float(sbar_eff)
    g_s_vec = np.asarray(g_s, float)
    Ydisp_prev = Ydisp_raw
    t_w_base = np.clip(t_w * tax_scale, 0.0, 1.0)

    # ---- 初始小农/资源/路径
    R0 = float(rb.resource_stock_quarters) * float(np.dot(np.asarray(rb.resource_intensity, float), Y0_f))
    if R0 <= 0:
        raise ValueError("realism: resource stock must be positive")
    # 人口路径
    g_pop_ann = _annual_growth_path(rb.pop_growth_initial_annual, rb.pop_growth_floor_annual,
                                    rb.pop_growth_decay_years, T + 1)
    pop_path = np.empty(T + 1)
    pop_path[0] = Pop0
    for t in range(T):
        pop_path[t + 1] = pop_path[t] * (1.0 + _quarter_growth(g_pop_ann[t]))
    # 技术路径：行业相对乘数取 pack.data.industry_growth（以 1 为中性）
    rel = np.asarray(d.industry_growth, float)
    if rel.shape != (ni,) or np.any(rel < 0):
        rel = np.ones(ni)
    g_tfp_ann = _annual_growth_path(rb.tfp_growth_initial_annual, rb.tfp_growth_floor_annual,
                                    rb.tfp_growth_decay_years, T)
    logA_path = np.zeros((T, ni))
    for t in range(1, T):
        dlog = np.log1p(float(g_tfp_ann[t - 1])) / 4.0 * rel
        logA_path[t] = logA_path[t - 1] + dlog
    g_th_ann = _annual_growth_path(rb.theta_growth_initial_annual, rb.theta_growth_floor_annual,
                                   rb.theta_growth_decay_years, T + 1)
    theta_path = np.empty(T + 1); theta_path[0] = theta0
    for t in range(T):
        theta_path[t + 1] = theta_path[t] * (1.0 + _quarter_growth(g_th_ann[t]))
    qA_path = np.full(T + 1, qA0)
    qdot = np.zeros(T)
    earmark = pol["earmark"]
    tau_A = np.asarray(pol["tau_A"], float)
    rA_path = np.maximum((r + delta_A + tau_A) * qA_path[:T] - qdot,
                         0.2 * (r + delta_A) * qA_path[:T])
    # 可选的种子化周期/不确定性冲击（默认 sigma=0 时全零，完全复现确定性基线）
    rng = np.random.default_rng(int(scenario.seed) + 19220000)
    tfp_shock_path = _ar1_path(rng, rb.tfp_shock_sigma_annual, rb.tfp_shock_persistence, T)
    inv_shock_path = _ar1_path(rng, rb.investment_shock_sigma_annual,
                               rb.investment_shock_persistence, T)
    world_trade_shock_path = _ar1_path(rng, rb.world_trade_shock_sigma_annual,
                                       rb.world_trade_shock_persistence, T)
    g_world_q = _quarter_growth(float(rb.world_growth_annual))
    world_path = np.power(1.0 + g_world_q, np.arange(T)) * np.exp(world_trade_shock_path)
    world_path[0] = 1.0
    # 小农 TFP 路径
    g_p_ann = _annual_growth_path(rb.peasant_tfp_growth_initial_annual,
                                  rb.peasant_tfp_growth_floor_annual,
                                  rb.peasant_tfp_growth_decay_years, T + 1)
    peasant_A_path = np.empty(T + 1); peasant_A_path[0] = 1.0
    for t in range(T):
        peasant_A_path[t + 1] = peasant_A_path[t] * (1.0 + _quarter_growth(g_p_ann[t]))
    # 政策路径：保留 pol 中的价格/税收/转移/工时卡；技术卡由现实主义路径覆盖
    x_path = pol["x"]
    nu_path = pol["nu"]
    kappa_path = pol["kappa"]
    phi_path = pol["phi"]
    ubi_path = pol["ubi"]
    w_min_path = np.maximum(np.asarray(pol["w_min"], float), float(p["w_min_0"]))
    cov_ub_path = pol["cov_ub"]
    rep_ub_path = pol["rep_ub"]
    inc_mult_path = pol["income_tax_mult"]
    cons_add_path = pol["cons_tax_add"]
    share_equal_path = pol["share_equal"]
    gov_eff_path = pol["gov_eff"]
    financing = pol["financing"]

    nlf_band = np.asarray(d.demography.nlf_band, float)
    sigma_age = np.asarray(d.demography.sigma_I_age, float)
    # 初始 Y_demand_prev（正式部门基期）与总产出
    Y_demand_prev = Y0_f.copy()
    Y_total_prev_val = total_Y0
    D_h0 = float(rb.household_debt_0_to_gdp) * total_Y0
    A_h0 = float(rb.household_assets_0_to_gdp) * total_Y0
    # 初始状态按净金融头寸净额化：家庭不会同时持有存款与未偿债务
    if D_h0 > 0.0 and A_h0 > 0.0:
        net_h0 = A_h0 - D_h0
        A_h0, D_h0 = max(net_h0, 0.0), max(-net_h0, 0.0)

    state = RealismState(
        L=grid.L0.copy(), w=grid.w0.copy(), KC=KC0, KA=KA0, p=np.ones(ni),
        ad_prev=ad_prev, alpha=alpha, B=B0, Ydisp_prev=Ydisp_prev.copy(),
        Pop=Pop0, P=P0, U=U0, NLF=NLF0, U_o=U_o0.copy(), T_stock=0.0,
        T_band=np.zeros(len(nlf_band)), w_bar_prev=w_bar0, w_trend=w_trend0,
        prod_smooth=prod0, labor_share_prev=labor_share0, u_formal_prev=u_formal0,
        Y_f_prev=Y0_f.copy(), Y_demand_prev=Y_demand_prev.copy(),
        Y_expect=Y0_f.copy(), Y_total_prev_val=Y_total_prev_val, R_stock=R0, tau_c_prev=tau_c0.copy(),
        sep_backlog=np.zeros_like(grid.L0), fiscal_mult_prev=fiscal_mult0,
        deficit_ratio_prev=0.0, t_w_eff_prev=t_w_base.copy(), household_debt=D_h0,
        interest_h_d_prev=np.zeros_like(sigma_W), household_assets=A_h0,
        interest_a_d_prev=np.zeros_like(sigma_W),
    )
    ctx = dict(
        grid=grid, base=base, p=p, d=d, ni=ni, no=no, T=T, start=scenario.horizon.start_year,
        pol=pol, rb=rb, pi=pi, po=po, Y0_f=Y0_f, Y_f0_sum=Y_f0_sum, total_Y0=total_Y0,
        P0=P0, Yp0=Yp0, G_share=G_share, g_share=g_share, sigma_W=sigma_W,
        sigma_adult=sigma_adult, sigma_pen=sigma_pen, sigma_ub=sigma_ub,
        omega_K=omega_K, omega_B=omega_B, s_d=s_d, sbar0=sbar0, g_s=g_s_vec,
        gamma=gamma, beta=beta,
        tau_c0=tau_c0, t_w_base=t_w_base, w_bar0=w_bar0, tax_scale=tax_scale,
        base_labor_share=labor_share0, ret_eff=ret_eff, R0=R0, pop_path=pop_path, logA_path=logA_path,
        theta_path=theta_path, qA_path=qA_path, rA_path=rA_path,
        peasant_A_path=peasant_A_path, x_path=x_path, nu_path=nu_path,
        tfp_shock_path=tfp_shock_path, inv_shock_path=inv_shock_path,
        world_path=world_path, world_trade_shock_path=world_trade_shock_path,
        kappa_path=kappa_path, phi_path=phi_path, ubi_path=ubi_path,
        w_min_path=w_min_path, cov_ub_path=cov_ub_path, rep_ub_path=rep_ub_path,
        inc_mult_path=inc_mult_path, cons_add_path=cons_add_path,
        share_equal_path=share_equal_path, gov_eff_path=gov_eff_path,
        financing=financing, nlf_band=nlf_band, sigma_age=sigma_age,
        earmark=earmark, tau_A=tau_A, cost_starts=int(1),
    )
    return state, ctx


def _peasant_absorption_cap(P: float, P0: float, P_min: float,
                            rb: PackRealism) -> float:
    """小农部门可吸收的劳动力上限（无复利再小农化）。

    早期小农仍占多数时允许一定回流（至多 1.25×当前，且不超过 1.25×P0）；
    城市化完成后（P ≤ P_min + buffer×P0）不再允许净回流，裁员进入正式失业池。
    """
    residual_cap = P_min + float(rb.peasant_absorption_buffer) * P0
    if P > residual_cap:
        return min(float(rb.peasant_absorption_mult) * P,
                   float(rb.peasant_absorption_mult) * P0)
    return P


def _checks_realism(q: dict) -> list[Check]:
    checks: list[Check] = []
    # I1: 人口/劳动核算（二元：正式就业 + 小农 + 正式失业 + 非劳动力 = 16+ 人口）
    r1 = max(
        rel_residual(q["Pop_next"], q["E_f_next"] + q["P_next"] + q["U_next"] + q["NLF_next"]),
        rel_residual(q["LF_next"], q["E_f_next"] + q["P_next"] + q["U_next"]),
        rel_residual(q["LF_next"], q["LFPR_next"] * q["Pop_next"]),
        rel_residual(float(np.sum(q["U_o"])), q["U"]),
    )
    checks.append(Check("I1", r1))
    # I2: 正式部门就业流量 + 二元流量
    r2 = max(
        float(np.max(np.abs(q["L_next"] - (q["L"] - q["S"] + q["H_hire"])) /
                     np.maximum(1.0, np.abs(q["L_next"])))),
        rel_residual(q["E_f_next"], q["E_f"] - float(q["S"].sum()) + float(q["H_hire"].sum())),
        rel_residual(q["U_next"], q["U"] + q["S_to_U"] - q["m_U"]),
        rel_residual(q["P_next"], q["P"] + q["S_to_P"] - q["m_P"]),
        rel_residual(q["NLF_next"], q["Pop_next"] - q["E_f_next"] - q["P_next"] - q["U_next"]),
        # 二元流量分区必须闭合：离职→小农/失业，雇佣→U/小农/NLF 来源之和
        rel_residual(q["S_to_P"] + q["S_to_U"], float(q["S"].sum())),
        rel_residual(q["m_U"] + q["m_P"] + q["m_N"], q["m_new"]),
        rel_residual(float(q["H_hire"].sum()), q["m_new"]),
        float(max(0.0, -np.min(q["S"]))), float(max(0.0, -np.min(q["H_hire"]))),
        float(max(0.0, -q["S_to_U"])), float(max(0.0, -q["S_to_P"])),
        float(max(0.0, -q["m_U"])), float(max(0.0, -q["m_P"])), float(max(0.0, -q["m_N"])),
    )
    checks.append(Check("I2", r2))
    # I3: 正式部门增加值恒等式
    Yv_f = float(np.dot(q["p"], q["Y"]))
    r3 = float(np.max(np.abs(q["p"] * q["Y"] - (q["W"] + q["GOS"] + q["T_A"])) /
                      np.maximum(1.0, np.abs(q["p"] * q["Y"]))))
    checks.append(Check("I3", r3))
    # I4: 市场最终需求实现 + 总支出恒等式（含小农自给消费）
    r4_market = rel_residual(q["Y_market_val"],
                             float(np.dot(q["p"], q["Cr"] + q["Gr"] + q["NXr"] + q["I_real"])))
    r4_total = rel_residual(q["Y_total_val"],
                            float(np.dot(q["p"], q["Cr"] + q["Gr"] + q["NXr"] + q["I_real"]))
                            + q["C_own_val"])
    checks.append(Check("I4", max(r4_market, r4_total)))
    # I5: 家庭可支配收入 = 市场消费 + 储蓄；家庭净金融资产 F=A−D 闭合（F_next = F_prev + ΣS_h − erosion）
    r5 = float(np.max(np.abs(q["Ydisp"] - (q["C_m"] + q["S_h"])) /
                      np.maximum(1.0, np.abs(q["Ydisp"]))))
    r5 = max(r5, rel_residual(q["household_assets_next"] - q["household_debt_next"],
                              q["household_assets_prev"] - q["household_debt_prev"]
                              + float(np.sum(q["S_h"])) - q["erosion"]))
    checks.append(Check("I5", r5))
    # I6: 政府债务
    checks.append(Check("I6", rel_residual(q["B_next"], q["B_prev"] + q["Def"])))
    # I7: 储蓄—投资（家庭储蓄中由通胀侵蚀的部分不形成可贷资金；对应 seigniorage 计入 S_gov）
    lhs = float(np.sum(q["S_h"])) - q["erosion"] + q["S_f_gross"] + q["S_gov"]
    rhs = float(np.dot(q["p"], q["I_real"])) + q["NX_val"]
    checks.append(Check("I7", rel_residual(lhs, rhs)))
    # I8: 资本存量
    r8 = max(
        float(np.max(np.abs(q["KC_next"] - ((1 - q["delta_C"]) * q["KC"] + q["I_C_real"])) /
                     np.maximum(1.0, np.abs(q["KC_next"])))),
        float(np.max(np.abs(q["KA_next"] - ((1 - q["delta_A"]) * q["KA"] + q["I_A_real"])) /
                     np.maximum(1.0, np.abs(q["KA_next"])))),
    )
    checks.append(Check("I8", r8))
    # I10: 正式生产/配给/市场实现
    r10 = max(
        float(np.max(np.abs(q["Y"] - np.minimum(q["Yd"], q["Yact"])) / np.maximum(1.0, np.abs(q["Y"])))),
        float(np.max(np.abs(q["ED"] - np.maximum(0.0, q["Yd"] - q["Yact"])) /
                     np.maximum(1.0, np.abs(q["ED"]) + 1.0))),
        float(np.max(np.abs(q["Y_market"] - q["Y_real_total"]) / np.maximum(1.0, np.abs(q["Y_market"])))),
        float(np.max(np.abs(q["Cr"] - q["xi_total"] * q["C_req"]) /
                     np.maximum(1.0, np.abs(q["Cr"])))),
        float(np.max(np.abs(q["Gr"] - q["xi_total"] * q["G_req"]) /
                     np.maximum(1.0, np.abs(q["Gr"])))),
        float(np.max(np.abs(q["I_real"] - q["xi_total"] * q["D_inv"]) /
                     np.maximum(1.0, np.abs(q["I_real"])))),
    )
    checks.append(Check("I10", r10))
    # I12: 边界
    b = max(
        float(np.max(np.maximum(0.0, -q["Y"]))), float(np.max(np.maximum(0.0, q["u"] - 1.0))),
        float(np.max(np.maximum(0.0, -q["u"]))), float(np.max(np.maximum(0.0, q["xi"] - 1.0))),
        float(np.max(np.maximum(0.0, -q["xi"]))), float(np.max(np.maximum(0.0, -q["L"]))),
        float(np.max(np.maximum(0.0, -q["p"]))), float(max(0.0, q["T_stock"] - q["NLF"])),
        float(max(0.0, -q["P_next"])), float(max(0.0, -q["U_next"])),
        float(max(0.0, -q["NLF_next"])), float(max(0.0, -q["R_next"])),
        float(max(0.0, float(np.max(q["ad"] - 1.0)))),
        float(max(0.0, float(np.max(q["alpha"] - 1.0)))),
        float(max(0.0, -q["Yp"])), float(max(0.0, q["Qm_eff"] - q["Yp"] - 1e-12)),
        float(max(0.0, -q["household_debt_next"])),
        float(max(0.0, -q["household_assets_next"])),
        float(max(0.0, min(q["household_assets_next"], q["household_debt_next"]))),
    )
    checks.append(Check("I12", b))
    # I13: 劳动时间/工资
    checks.append(Check("I13", rel_residual(q["H"], 13.0 * q["h_base"] * q["phi"] * q["E_f"])))
    # I14: 消费价格楔子/税收/转移/资源
    # 固定相对价格 p≡1 是 M2.5–M2.7 的显式假设；在 p=1 下 CPI 独立地等于
    # Σω + ω·τ_c（若未来引入相对价格 p≠1，这里会失败并提醒同步更新 CPI 口径）。
    cpi_fixed_p = float(np.sum(q["omega_CPI"])) + float(np.dot(q["omega_CPI"], q["tau_c"]))
    r14 = max(
        float(np.max(np.abs(q["p"] - 1.0))),
        rel_residual(q["CPI"], cpi_fixed_p),
        # pack YAML 舍入误差与 schema 的 sum=1±1e-6 容差对齐
        float(max(0.0, abs(float(np.sum(q["omega_CPI"])) - 1.0) - 1e-6)),
        float(max(0.0, -q["CPI"])),
        rel_residual(float(np.sum(q["T_d"])), q["T_direct"]),
        rel_residual(float(np.sum(q["Tr_d"])), q["Tr_total"]),
        float(max(0.0, -q["R_next"])),
    )
    checks.append(Check("I14", r14))
    return checks


def _quarter_eval_realism(state: RealismState, ctx: dict, t: int, controls: dict | None = None):
    d = ctx["d"]; rb: PackRealism = ctx["rb"]
    grid, base, p = ctx["grid"], ctx["base"], ctx["p"]
    ni, no = ctx["ni"], ctx["no"]
    pi, po = ctx["pi"], ctx["po"]
    pol = ctx["pol"]
    controls = controls or {"tax_mult": 1.0, "cons_add": 0.0, "cut": 1.0}
    ablation = frozenset()
    sw = SwitchState()

    # ---- 路径变量
    theta_t = float(ctx["theta_path"][t])
    qA_t = float(ctx["qA_path"][t])
    rA_t = float(ctx["rA_path"][t])
    phi_t = float(ctx["phi_path"][t])
    ubi_t = float(ctx["ubi_path"][t])
    w_min_t = float(ctx["w_min_path"][t])
    cov_ub_t = float(ctx["cov_ub_path"][t])
    rep_ub_t = float(ctx["rep_ub_path"][t])
    x_t = ctx["x_path"][t]
    nu_t = ctx["nu_path"][t]
    kappa_t = ctx["kappa_path"][t]
    share_equal = float(ctx["share_equal_path"][t])
    earmark = ctx["earmark"][t]
    tau_A_t = float(ctx["tau_A"][t])
    tau_c_t = np.clip(ctx["tau_c0"] + float(ctx["cons_add_path"][t]) + float(controls["cons_add"]),
                      -0.9, 5.0)
    gov_eff = float(ctx["gov_eff_path"][t])
    r = float(p["r"]); delta_C = float(p["delta_C"]); delta_A = float(p["delta_A"])

    # 资源稀缺因子：R/R0 下降 → 生产 TFP 受约束；下限 0.10 代表替代/回退技术，
    # 避免把资源耗尽写成瞬时文明崩溃（现实中价格/替代/创新会平滑调整）。
    R_ratio = float(np.clip(state.R_stock / max(ctx["R0"], 1e-12), 0.0, 1.0))
    res_log = float(rb.resource_scarcity_elasticity) * np.log(max(R_ratio, 0.10))
    tfp_shock = float(ctx["tfp_shock_path"][t])
    inv_shock = float(ctx["inv_shock_path"][t])
    logA_vec = ctx["logA_path"][t] + res_log + tfp_shock
    # evaluate_meso 的 t 只用于 exp(g_i*t)：传 t=1 与累计 logA 等价
    t_eval = 1

    # ---- Step 1: 小农产出与容量
    P = float(state.P)
    P0 = float(ctx["P0"]); Yp0 = float(ctx["Yp0"])
    beta_p = 1.0 - float(rb.peasant_land_alpha)
    A_p = float(ctx["peasant_A_path"][t])
    if P > 0:
        Yp = Yp0 * A_p * (P / P0) ** beta_p
    else:
        Yp = 0.0
    s_mkt = float(np.clip(
        rb.peasant_market_share_0
        + float(rb.peasant_market_integration_gain) * (1.0 - P / P0), 0.05, 0.95))
    Qm = s_mkt * Yp
    C_own = max(0.0, Yp - Qm)

    L_full = state.L + state.U_o[None, :] * state.L / np.maximum(state.L.sum(axis=0)[None, :], 1e-12)
    ev_cap = evaluate_meso(grid, base, p, L_full, state.KC, state.KA, theta_t, state.ad_prev,
                           state.alpha, t=t_eval, phi=phi_t, x=x_t, g_i=logA_vec,
                           kappa=kappa_t, sw=sw)
    Ycap_f = ev_cap["Y_act"]
    Ypot_f_val = float(np.dot(state.p, Ycap_f))
    Ypot_total_val = Ypot_f_val + float(state.p[pi]) * Yp
    # 当前就业下的实际产能（与 Step 4 生产同一口径）；Step 4 复用此 ev_now，避免重复求解。
    ev_now = evaluate_meso(grid, base, p, state.L, state.KC, state.KA, theta_t, state.ad_prev,
                           state.alpha, t=t_eval, phi=phi_t, x=x_t, g_i=logA_vec,
                           kappa=kappa_t, sw=sw)

    # ---- Step 2: 投资需求（基于上一期实际/需求，且以容量为锚）
    exp_cap = max(0.0, float(rb.capacity_expansion_cap))
    # 平滑预期产出（适应性预期），避免“当期需求下降→K* 下降→投资下降→需求再下降”
    # 的加速数自我强化崩溃；投资预期只缓慢跟随实际产出。
    Y_exp_raw = state.Y_expect
    Y_exp = np.minimum(np.maximum(Y_exp_raw, 0.35 * Ycap_f),
                       (1.0 + exp_cap) * np.maximum(Ycap_f, 1e-12))
    fast_cap = (np.max(np.abs(Y_exp - base.Y0) / np.maximum(1.0, np.abs(base.Y0))) < 1e-6)
    if fast_cap:
        Kc_star, Ka_star = state.KC.copy(), state.KA.copy()
    else:
        # CRS 成本最小化的长期资本目标。kappa≈1（Cobb–Douglas）时最优 K^C/Y
        # 只由资本成本份额 psi/r_C 决定，与工资/技术路径无关；直接按比例缩放比
        # 每季 SLSQP 更稳定（SLSQP 在 1940 年代样本上曾出现失效/发散解）。
        if abs(float(p["kappa"]) - 1.0) < 0.05:
            psi_i = np.clip((r + delta_C) * base.KC0 / np.maximum(base.Y0, 1e-12), 0.05, 0.95)
            Kc_star = psi_i * np.maximum(Y_exp, 0.0) / max(r + delta_C, 1e-12)
        else:
            long_sol = solve_long_run(grid, base, p, theta_t, state.ad_prev, state.alpha,
                                      t_eval, phi_t, x_t, logA_vec, state.w, Y_exp,
                                      r + delta_C, np.full(ni, rA_t),
                                      n_starts=int(ctx.get("cost_starts", 1)))
            Kc_star = long_sol.KC
            if (not long_sol.success) or (not np.all(np.isfinite(Kc_star))) or np.any(Kc_star < 0):
                ratio = np.clip(Y_exp / np.maximum(state.Y_f_prev, 1e-12), 0.5, 2.0)
                Kc_star = state.KC * ratio
        # 1922 年几乎没有 AI/自动化资本：KA 保持在极小的基期占位水平，不随产出放大；
        # 否则 0.2% 的初始 AI 份额会在百年后变成替代全部劳动的“机器人经济”。
        theta_factor = float(np.clip((float(p["theta0"]) / max(theta_t, 1e-9)) ** 0.5, 0.1, 2.0))
        Ka_star = base.KA0 * theta_factor
    lam = float(rb.investment_adjust_speed)
    # 总投资包含不可压缩的维护性更新投资（即使 K* 低于 K，也不至于把总投资压到 0）
    I_C_des = np.maximum(0.85 * delta_C * state.KC,
                         delta_C * state.KC + lam * (Kc_star - state.KC))
    I_A_des = np.maximum(0.85 * delta_A * state.KA,
                         delta_A * state.KA + lam * (Ka_star - state.KA))
    if abs(inv_shock) > 1e-12:
        conf = float(np.clip(np.exp(inv_shock), 0.65, 1.45))
        I_C_des = I_C_des * conf
        I_A_des = I_A_des * conf
    if rb.investment_profit_sensitivity > 0.0:
        profit_share = 1.0 - float(state.labor_share_prev)
        profit_mult = float(np.clip(
            1.0 + float(rb.investment_profit_sensitivity) *
            (profit_share - float(rb.profit_share_target)), 0.65, 1.35))
        I_C_des = I_C_des * profit_mult
        I_A_des = I_A_des * profit_mult
    E_I = I_C_des + qA_t * I_A_des
    cap_I_val = float(rb.max_investment_share) * Ypot_total_val
    B_I = np.asarray(d.investment.B_I, float)
    D_inv_val = float(np.dot(state.p, (B_I @ E_I) / np.maximum(state.p, 1e-12)))
    if D_inv_val > cap_I_val and D_inv_val > 0:
        fac = cap_I_val / D_inv_val
        I_C_des = I_C_des * fac; I_A_des = I_A_des * fac
        E_I = I_C_des + qA_t * I_A_des
    D_inv = (B_I @ E_I) / np.maximum(state.p, 1e-12)

    # ---- Step 3: 需求
    # 财政规则提前计算：使消费预算能预期当期收入税/消费税变化，避免税收突变时
    # 家庭“超限负储蓄”（旧实现用上期 Ydisp，收入税卡可让 S_h/Ydisp≈-74%）。
    b_prev_ratio = state.B / max(state.Y_total_prev_val, 1e-12)
    deficit_penalty = max(0.0, state.deficit_ratio_prev - float(rb.max_deficit_ratio))
    fiscal_adj = float(np.clip(
        float(rb.fiscal_debt_feedback) * (b_prev_ratio - float(rb.fiscal_debt_target))
        + 2.0 * deficit_penalty, -0.85, 0.55))
    fiscal_mult = float(np.clip(
        float(controls.get("tax_mult", 1.0)) * float(ctx["inc_mult_path"][t]) * (1.0 + fiscal_adj),
        0.10, 2.5))
    t_w_eff = np.clip(ctx["t_w_base"] * fiscal_mult, 0.0, 1.0)
    den_tax = np.maximum(1.0 - state.t_w_eff_prev, 1e-6)
    # 家庭储蓄倾向：1922 年基期为负（生存型负储蓄/初始债务），按 transition_years 向
    # household_saving_rate_target 指数过渡（发展/收入上升 → 储蓄率上升，C 级一般先验）。
    if rb.household_saving_rate_target is None:
        s_d_t = ctx["s_d"]
    else:
        frac = 1.0 - float(np.exp(-t / max(4.0 * float(rb.household_saving_rate_transition_years), 1e-9)))
        sbar_t = ctx["sbar0"] + (float(rb.household_saving_rate_target) - ctx["sbar0"]) * frac
        s_d_t = np.clip(sbar_t * ctx["g_s"], -0.999, 0.999)
    # M2.7：家庭债务存量利息（按收入份额分摊），并计入当期消费预算与债务上限。
    # M2.8：家庭资产（储蓄/银行债权）按 r·share 计息，由企业 NOS 支付并计入可支配收入；
    # 生命周期财富效应：按 household_wealth_consumption_rate_annual 每年动用资产消费。
    # 固定价格/短缺经济下持续超额需求造成强制储蓄；repressed inflation 侵蚀资产（见 Step 10）。
    debt_interest_h = float(p["r"]) * max(state.household_debt, 0.0)
    debt_interest_d = debt_interest_h * ctx["sigma_W"]
    asset_interest_h = float(p["r"]) * float(rb.household_asset_interest_share) * max(
        state.household_assets, 0.0)
    asset_interest_d = asset_interest_h * ctx["sigma_W"]
    wealth_draw_h = _quarter_growth(float(rb.household_wealth_consumption_rate_annual)) * max(
        state.household_assets, 0.0)
    wealth_draw_d = wealth_draw_h * ctx["sigma_W"]
    yd_gross_prev = state.Ydisp_prev + state.interest_h_d_prev
    taxable_prev_approx = yd_gross_prev / den_tax + (asset_interest_d - state.interest_a_d_prev)
    yd_for_les = np.maximum(0.0, taxable_prev_approx * (1.0 - t_w_eff) - debt_interest_d) \
        + wealth_draw_d
    C_d = _les_demand(yd_for_les, state.p, tau_c_t, ctx["gamma"], ctx["beta"], s_d_t)
    # 家庭借贷/资产缓冲上限：(1) 单季消费 ≤ (1+credit_limit)·可支配收入 + 可动用资产；
    # (2) 债务存量 ≤ debt_limit_ratio·4·可支配收入（年化 4 季），余额决定可用净借贷。
    C_val = float(np.dot((1.0 + tau_c_t) * state.p, C_d.sum(axis=0)))
    ydisp_val = float(np.sum(yd_for_les))
    assets_avail = max(state.household_assets, 0.0)
    debt_limit_val = float(rb.household_debt_limit_ratio) * 4.0 * max(ydisp_val, 0.0)
    debt_headroom = max(0.0, debt_limit_val - max(state.household_debt, 0.0))
    max_C_val = min((1.0 + float(rb.household_credit_limit)) * max(ydisp_val, 0.0) + assets_avail,
                    max(ydisp_val, 0.0) + assets_avail + debt_headroom)
    if C_val > max_C_val and C_val > 0:
        C_d = C_d * (max_C_val / C_val)
    C_req = C_d.sum(axis=0)

    # 政府购买：基期份额 + 政策卡 + 逆周期 stabilizer
    u_prev = state.u_formal_prev
    g_stab = float(rb.fiscal_g_stabilizer) * max(0.0, u_prev - float(p["u_ref"]))
    # 债务高于目标时压缩支出；政府净金融资产过多（B/Y 低于目标）时扩大支出
    b_gap = b_prev_ratio - float(rb.fiscal_debt_target)
    g_cons = min(0.06, 0.10 * max(0.0, b_gap))
    g_expand = 0.05 * max(0.0, -b_gap)
    G_share_val = (ctx["g_share"] + gov_eff + g_stab - g_cons + g_expand) * Ypot_total_val
    G_share_val = max(0.04 * Ypot_total_val, G_share_val)  # 基本政府购买下限，避免债务紧缩把 G 压到 0
    G_req = G_share_val * ctx["G_share"] / np.maximum(state.p, 1e-12)

    nx_share = float(p["nx_share"])
    if rb.export_share_0 > 0.0 or rb.import_share_0 > 0.0:
        # 简单开放经济：出口随世界需求指数增长，进口随国内潜在产出增长；
        # 净出口按政府购买行业权重分摊（C 级一般先验；不跟踪国外资产存量）。
        world_idx = float(ctx["world_path"][t])
        dom_idx = Ypot_total_val / max(ctx["total_Y0"], 1e-12)
        nx_val = (rb.export_share_0 * world_idx - rb.import_share_0 * dom_idx) * ctx["total_Y0"]
        NX_req = nx_val * ctx["G_share"] / np.maximum(state.p, 1e-12)
    elif abs(nx_share) > 1e-12:
        NX_req = nx_share * Ypot_total_val * np.asarray(d.demand.NX_share, float) / np.maximum(state.p, 1e-12)
    else:
        NX_req = np.zeros(ni)

    # M2.8：投资作为“消费/政府优先后的剩余”吸收市场供给（计划经济中投资是余额；
    # 避免统一 xi 把家庭消费压到收入以下造成过大强制储蓄与货币幻觉积累）。
    # 口径：市场供给潜力 = 充分就业潜在产出 Ypot_f（含失业者 L_full 的产能）+ 小农市场销售 Qm
    #（不含小农自给消费 C_own）；需求按 p 计量。注意：当前实际产出受 state.L 限制（Step4），
    # 因此留有的残差缺口 ≈ 就业—产能缺口（含部门错配），对应一部分强制储蓄（见 docs/m28 §4）。
    Ypot_market_val = Ypot_f_val + float(state.p[pi]) * Qm
    C_basic_val_curr = float(np.dot(state.p, C_req))
    G_val_req = float(np.dot(state.p, G_req))
    NX_val_req = float(np.dot(state.p, NX_req))
    resid_I = max(0.0, Ypot_market_val - C_basic_val_curr - G_val_req - NX_val_req)
    D_inv_val_cur = float(np.dot(state.p, D_inv))
    if D_inv_val_cur > resid_I + 1e-12 and D_inv_val_cur > 0:
        fac_I = resid_I / D_inv_val_cur
        I_C_des = I_C_des * fac_I
        I_A_des = I_A_des * fac_I
        D_inv = D_inv * fac_I

    D = C_req + D_inv + G_req + NX_req
    # 小农市场销售与农业需求：优先使用小农销售，剩余由正式农业供给
    Qm_eff = min(Qm, max(0.0, float(D[pi])))
    C_own_eff = max(0.0, Yp - Qm_eff)
    D_formal = D.copy()
    D_formal[pi] = max(0.0, D[pi] - Qm_eff)
    Yd_f = D_formal

    # ---- Step 4: 正式生产/配给/规则 R（市场化总供给 = 正式 + 小农销售）
    ev = ev_now
    Yact_f = ev["Y_act"]
    Y_f = np.minimum(Yd_f, Yact_f)
    xi_f = np.where(Yd_f > 0, Y_f / np.where(Yd_f > 0, Yd_f, 1.0), 1.0)
    ED_f = np.maximum(0.0, Yd_f - Yact_f)
    u_cap = np.where(Yact_f > 0, Y_f / np.where(Yact_f > 0, Yact_f, 1.0), 0.0)
    Y_market = Y_f.copy()
    Y_market[pi] += Qm_eff
    Y_real_total = np.minimum(D, Y_market)  # Y_market <= D by construction
    xi_total = np.where(D > 1e-12, Y_real_total / np.where(D > 1e-12, D, 1.0), 1.0)
    ED_total = np.maximum(0.0, D - Y_market)
    C_real = xi_total * C_req
    G_real = xi_total * G_req
    NX_real = xi_total * NX_req
    I_real = xi_total * D_inv
    C_d_real = np.where(C_req[None, :] > 0,
                        C_d * (C_real / np.where(C_req > 0, C_req, 1.0))[None, :], 0.0)
    ad_t = ev["ad"]
    # 农业超额需求要按含小农供给的总供给计算
    supply_cap = Yact_f.copy()
    supply_cap[pi] += Yp
    delta_u = np.maximum(0.0, D / np.maximum(supply_cap, 1e-12) - 1.0)

    # ---- Step 5: 正式劳动需求（订单/产能预期约束：不因不可实现的超额需求无限招工）
    Y_lab_target = np.minimum(Yd_f, (1.0 + max(0.0, float(rb.capacity_expansion_cap))) * Yact_f)
    n_starts = int(ctx.get("cost_starts", 1))
    if np.max(np.abs(Y_lab_target - Yact_f) / np.maximum(1.0, np.abs(Y_lab_target))) < 1e-6:
        L_des = state.L.copy()
    else:
        sol = solve_labor_demand(grid, base, p, state.KC, state.KA, theta_t, state.ad_prev,
                                 state.alpha, t_eval, phi_t, x_t, logA_vec, state.w, Y_lab_target,
                                 L_init=state.L, n_starts=n_starts, robust=True)
        L_des = sol.L
        if (not sol.success) or (not np.all(np.isfinite(L_des))) or np.any(L_des < 0.0):
            ratio = float(np.clip(Y_lab_target.sum() / max(Yact_f.sum(), 1e-12), 0.3, 2.0))
            L_des = state.L * ratio
        # 劳动调整成本/劳动囤积：企业按期望产出逐步调整雇佣，避免产出小幅波动
        # 被固定资本下的 1/(1-ψ) 放大成大规模裁员—需求塌陷螺旋。
        L_des = state.L + 0.40 * (L_des - state.L)
    mask_pos = grid.mask & (state.L > 0)
    if np.any(mask_pos) and np.max(np.abs(L_des[mask_pos] - state.L[mask_pos]) /
                                   np.maximum(state.L[mask_pos], 1e-12)) < 1e-3:
        L_des = state.L.copy()

    # ---- Step 6: 二元劳动市场流量
    E_f = float(state.L.sum())
    s_cap = float(p["s_max"]) * state.L
    quits = float(rb.friction_sep_rate) * state.L
    S_layoff_star = np.maximum(0.0, state.L - L_des) + state.sep_backlog
    S_star = S_layoff_star + quits
    S = np.minimum(S_star, s_cap)
    sep_backlog_next = np.maximum(0.0, S_star - S)
    S_total = float(S.sum())
    # 裁员可返回小农家庭部门（土地吸收）；摩擦性离职进入正式失业池寻找新工作
    layoff_actual = np.minimum(S_layoff_star, s_cap)
    layoff_total = float(layoff_actual.sum())
    P_min = float(rb.min_peasant_labor_share) * P0
    P_cap = _peasant_absorption_cap(state.P, P0, P_min, rb)
    P_room = max(0.0, P_cap - state.P)
    S_to_P = min(layoff_total, P_room)
    S_to_U = max(0.0, S_total - S_to_P)

    if rb.pop_growth_income_response > 0.0:
        # 内生人口转型：实际人均产出相对基期越高，人口增速越接近下限
        income0 = float(ctx["total_Y0"]) / max(float(ctx["pop_path"][0]), 1e-12)
        income_ratio = (state.Y_total_prev_val / max(state.Pop, 1e-12)) / max(income0, 1e-12)
        g_ann = float(rb.pop_growth_floor_annual) + (
            float(rb.pop_growth_initial_annual) - float(rb.pop_growth_floor_annual)) * \
            float(np.exp(-float(rb.pop_growth_income_response) * max(np.log(max(income_ratio, 1e-12)), 0.0)))
        Pop_next = float(state.Pop) * (1.0 + _quarter_growth(g_ann))
    else:
        Pop_next = float(ctx["pop_path"][t + 1]) if t + 1 < len(ctx["pop_path"]) else float(state.Pop)
    delta_pop = Pop_next - state.Pop
    U_avail = state.U + S_to_U
    P_avail = state.P + S_to_P
    NLF_avail = max(0.0, state.NLF + delta_pop)

    # 小农收入/保留工资与迁移意愿
    p_ag_now = float(state.p[pi])
    peasant_income_per_worker = p_ag_now * Yp / max(state.P, 1e-12) if state.P > 0 else 0.0
    reservation_wage = peasant_income_per_worker * (1.0 + float(rb.migration_cost))
    mig_ratio = state.w_bar_prev / max(reservation_wage, 1e-12) if reservation_wage > 0 else 2.0
    mig_prob = float(np.clip(0.10 + 0.90 * (mig_ratio - 1.0) / 0.6, 0.0, 1.0))
    S_U = U_avail
    S_P = P_avail * mig_prob * float(rb.migration_search_rate)
    # 小农部门保留最低份额（家庭农业不会在模型中完全归零）
    max_migrate = max(0.0, P_avail - P_min)
    S_P = min(S_P, max_migrate)
    # 劳动参与上限：保留最低非劳动力（学生/照护/退休等），不能把 16+ 人口吸干
    NLF_min = (1.0 - float(rb.max_lfpr)) * Pop_next
    S_N = max(0.0, NLF_avail - NLF_min) * float(p["kappa_s_I"])
    E_o = state.L.sum(axis=0)
    # 匹配池只含待业者/小农/非劳动力，避免在职搜索把净新增雇佣完全挤出
    Pool = S_U + S_P + S_N
    # 空缺 = 替换离职/解雇 + 净扩张
    V_des = np.maximum(0.0, L_des - (state.L - S))
    V_tot = float(V_des.sum())
    if Pool > 1e-12 and V_tot > 1e-12:
        m = min(float(p["m_0"]) * (Pool ** float(p["alpha_m"])) * (V_tot ** (1.0 - float(p["alpha_m"]))),
                V_tot, Pool)
    else:
        m = 0.0
    new_pool = Pool
    m_new = m
    m_new = min(m_new, V_tot, new_pool, max(0.0, Pop_next - (E_f - S_total)),
                float(rb.max_hiring_rate_quarter) * max(E_f, 1.0) + S_total)
    if new_pool > 1e-12:
        m_U = m_new * S_U / new_pool
        m_P = m_new * S_P / new_pool
        m_P = min(m_P, max_migrate)
        m_N = m_new * S_N / new_pool
        # 若小农迁移被下限截断，剩余名额按 U/NLF 比例补足
        rem = m_new - (m_U + m_P + m_N)
        if abs(rem) > 1e-12 and (S_U + S_N) > 1e-12:
            m_U += rem * S_U / (S_U + S_N)
            m_N += rem * S_N / (S_U + S_N)
        # 失业池匹配摩擦上限：每季最多招聘 cap×U，剩余失业保留为自然失业
        if rb.max_unemployment_hiring_rate < 1.0:
            cap_u = rb.max_unemployment_hiring_rate * S_U
            if m_U > cap_u:
                m_U = cap_u
                m_new = m_U + m_P + m_N
    else:
        m_U = m_P = m_N = 0.0
    # 来源职业分布（正式失业 + 小农在农村职业 + NLF）
    U_o_avail = state.U_o + (S_to_U * S.sum(axis=0) / S_total if S_total > 1e-12 else 0.0)
    src_occ = U_o_avail.copy()
    src_occ[po] += S_P
    formal_occ_share = E_o / max(E_f, 1e-12)
    src_occ += S_N * formal_occ_share
    if src_occ.sum() <= 1e-12:
        src_occ = formal_occ_share * max(Pool, 1e-12)
    if m_new > 1e-12 and V_tot > 1e-12:
        dist = np.asarray(d.skill_distance, float)
        theta_m = max(float(p["theta_m"]), 1e-12)
        src_share = src_occ / max(src_occ.sum(), 1e-12)
        occ_factor = np.empty(no)
        for o in range(no):
            occ_factor[o] = float(np.sum(src_share * np.exp(-dist[:, o] / theta_m)))
        dest_w = V_des * occ_factor[None, :]
        H_hire = _waterfill(m_new, V_des, dest_w)
    else:
        H_hire = np.zeros_like(state.L)
    L_next = np.maximum(state.L - S + H_hire, 0.0)
    E_next = float(L_next.sum())
    U_next = max(0.0, U_avail - m_U)
    P_next = max(0.0, P_avail - m_P)
    NLF_next = max(0.0, Pop_next - E_next - U_next - P_next)
    # 若人口下降导致 NLF_next 为负，按比例压缩 P/U（保持恒等式）
    if E_next + U_next + P_next > Pop_next + 1e-9:
        excess = E_next + U_next + P_next - Pop_next
        # 先从 U 扣，再 P
        du = min(U_next, excess); U_next -= du; excess -= du
        dp = min(P_next, excess); P_next -= dp; excess -= dp
        NLF_next = max(0.0, Pop_next - E_next - P_next - U_next)
    LF_next = E_next + P_next + U_next
    LFPR_next = LF_next / max(Pop_next, 1e-12)
    # 失业按职业分布
    u_share = U_o_avail + S.sum(axis=0) * 0.0
    if u_share.sum() <= 1e-12:
        u_share = E_o + 1e-12
    U_o_next = U_next * (u_share / u_share.sum())
    if U_o_next.shape != (no,):
        U_o_next = U_next * formal_occ_share
    T_stock_t = 0.0
    T_band_t = np.zeros_like(ctx["nlf_band"])

    # ---- Step 7: 工资—生产率—分配冲突
    E_f_curr = E_f
    # 名义/相对价格口径的劳动生产率：与劳动份额目标一致；若只用固定基期产出，
    # 相对价格下降的成长部门会使 GDP 平减指数走低而劳动份额被动升向 1。
    Y_f_real = float(np.sum(Y_f))
    prod_t = float(np.dot(state.p, Y_f) / max(E_f_curr, 1e-12))
    prod_prev = max(float(state.prod_smooth), 1e-12)
    prod_new = float(np.exp(np.log(prod_prev) + float(rb.wage_prod_smoothing) *
                            (np.log(max(prod_t, 1e-12)) - np.log(prod_prev))))
    g_prod = float(np.log(max(prod_new, 1e-12) / prod_prev))
    # 生产率剧烈波动/下降时，工资趋势下行有名义/实际刚性。
    # 用 exp(g) 与 prod_smooth 的几何平滑保持一致；用 (1+g) 会让 w_trend/prod 每季
    # 漂移约 g²/2，长期使均衡劳动份额偏离 share_target（200 年约 -0.6pp）。
    g_prod_wage = max(g_prod, -0.015)
    w_trend_new = float(state.w_trend * np.exp(g_prod_wage))
    u_prev = state.u_formal_prev
    phi_u = float(np.clip(1.0 - float(rb.wage_beta_u) * (u_prev - float(p["u_ref"])), 0.70, 1.15))
    share_target = float(rb.labor_share_target) \
        + float(rb.share_target_urban_gain) * (1.0 - state.P / max(P0, 1e-12)) \
        - float(rb.share_target_unemployment_sensitivity) * (u_prev - float(p["u_ref"]))
    share_target = float(np.clip(share_target, 0.35, 0.75))
    dist_mult = float(np.clip(1.0 + float(rb.wage_share_feedback) *
                              (share_target - state.labor_share_prev), 0.60, 1.40))
    # w_trend 以基期劳动份额 b0 锚定（w_trend0/prod0=b0）。若直接用 w_trend*dist_mult，
    # 均衡劳动份额会被稀释为 s=(b0+b0·f·s*)/(1+b0·f)≈0.53（f=0.8,b0=0.5），远达不到
    # share_target≈0.60。乘以 share_target/b0 后，均衡 s=s*，目标才真正是目标。
    share_anchor = max(float(ctx.get("base_labor_share", rb.formal_wage_share_0)), 1e-6)
    w_target = w_trend_new * phi_u * dist_mult * (share_target / share_anchor)
    # 保留工资/最低工资地板
    w_floor = max(w_min_t, 0.95 * reservation_wage)
    w_target = max(w_target, w_floor)
    scale_target = w_target / max(float(state.w_bar_prev), 1e-12)
    ratio_w = max(scale_target, 1e-12)
    kappa_w = float(rb.wage_kappa_up) if ratio_w >= 1.0 else float(rb.wage_kappa_down)
    w_new = state.w * np.exp(kappa_w * np.log(ratio_w))
    # 最小工资/保留工资
    w_new = np.maximum(w_new, w_min_t)
    # 职业间保留工资地板（按 cell 中位/平均做底，避免所有单元低于保留工资）
    w_new = np.maximum(w_new, 0.80 * w_floor)
    W_raw = (w_new * phi_t * state.L).sum(axis=1)

    # ---- Step 8: 价格
    C_cost = W_raw + (r + delta_C) * state.KC + rA_t * state.KA
    c_n = C_cost / np.maximum(Yact_f, 1e-12)
    m_i = np.asarray(d.markup, float)
    p_raw = state.p * (1.0 + float(p["kappa_p"]) * ((1.0 + m_i) * c_n / state.p - 1.0)
                       + float(p["kappa_u"]) * delta_u)
    p_raw = np.maximum(p_raw, 1e-6)
    CPI_raw = float(np.sum(np.asarray(d.tax.omega_CPI, float) * (1.0 + tau_c_t) * p_raw))
    # M2.5 是固定相对价格的实际量模型：不让未建模的货币/相对价格预期反馈
    # 反过来制造工资—价格螺旋和部门价格发散；M2 的 p 路径仍保留用于价格分析。
    p_new = np.ones(ni)

    # ---- Step 9: 企业偿付能力/工资欠款上限（防止劳动份额 > 1）
    T_A_i = tau_A_t * qA_t * state.KA
    pY_i = p_new * Y_f
    max_W_i = np.maximum(0.0, (1.0 - float(rb.min_profit_share)) * pY_i - T_A_i)
    factor_i = np.where(W_raw > max_W_i, max_W_i / np.maximum(W_raw, 1e-12), 1.0)
    factor_i = np.clip(factor_i, 0.0, 1.0)
    W_i = W_raw * factor_i
    w_new = w_new * factor_i[:, None]
    W_total = float(W_i.sum())
    # 实际平均工资（按就业加权）
    w_bar_new = float((w_new * phi_t * state.L).sum() / max(E_f_curr, 1e-12))
    GOS = p_new * Y_f - W_i - T_A_i
    DEP = delta_C * state.KC + delta_A * qA_t * state.KA
    NOS = float((GOS - DEP).sum())
    Y_f_val = float(np.dot(p_new, Y_f))
    p_ag_new = float(p_new[pi])
    Qm_eff_val = p_ag_new * Qm_eff
    C_own_eff_val = p_ag_new * C_own_eff
    Yp_val = p_ag_new * Yp
    Y_market_val = Y_f_val + Qm_eff_val
    Y_total_val = Y_f_val + Yp_val
    I_val = float(np.dot(p_new, I_real))
    G_val = float(np.dot(p_new, G_real))
    NX_val = float(np.dot(p_new, NX_real))
    T_tc = float(np.sum(tau_c_t * p_new * C_real))
    T_A_val = float(T_A_i.sum())

    # ---- Step 10: 收入/财政/分位账本
    Tr_pen = float(p["pen_t"]) * float(p["elig_share"]) * state.Pop
    Tr_ub = cov_ub_t * rep_ub_t * w_bar_new * U_next
    Tr_ubi = ubi_t * float(p["theta_adult"]) * state.Pop
    Tr_ret = 0.0
    Tr_div = T_A_val if earmark == "dividend" else 0.0
    Tr_total = Tr_pen + Tr_ub + Tr_ubi + Tr_ret + Tr_div

    W_d = ctx["sigma_W"] * W_total
    Yp_cash_d = np.asarray(rb.peasant_income_weights, float) * Qm_eff_val
    # M2.8：家庭资产利息由企业 NOS 支付（储蓄通过银行体系转化为企业外部融资），
    # 先扣利息再分配股息/留存，保持私人部门收入与 I7 储蓄—投资恒等式闭合。
    # 注意：不对 NOS_pay 做零下限——极端冲击下 NOS 可为负（折旧 > 营业盈余），
    # 截断会破坏 GOS/NOS 的部门会计恒等式并触发 I7。
    NOS_pay = NOS - asset_interest_h
    div_d = (1.0 - share_equal) * ctx["omega_K"] * (1.0 - float(ctx["ret_eff"])) * NOS_pay \
        + share_equal * ctx["sigma_adult"] * (1.0 - float(ctx["ret_eff"])) * NOS_pay
    # 债务利息：正债务支付利息；负债务（政府净金融资产）只按较低利率计息，避免无限负债务复利
    r_debt = r + 0.02 * max(0.0, b_prev_ratio - float(rb.fiscal_debt_target))
    if state.B < 0:
        r_debt = min(r_debt, 0.5 * r)
    interest_d = ctx["omega_B"] * r_debt * state.B
    Tr_d = ctx["sigma_pen"] * Tr_pen + ctx["sigma_ub"] * Tr_ub \
        + ctx["sigma_adult"] * (Tr_ubi + Tr_ret + Tr_div)
    taxable_d = W_d + Yp_cash_d + div_d + interest_d + Tr_d + asset_interest_d
    # t_w_eff 已在 Step 3 按债务率目标 + 赤字上限罚项计算
    T_direct_d = t_w_eff * taxable_d
    # M2.7：家庭债务利息（按收入份额分摊），利息收入归国家银行/政府，保持部门闭合。
    interest_h = float(p["r"]) * max(state.household_debt, 0.0)
    interest_h_d = interest_h * ctx["sigma_W"]
    Ydisp = taxable_d - T_direct_d - interest_h_d
    C_m_d = np.sum((1.0 + tau_c_t)[None, :] * p_new[None, :] * C_d_real, axis=1)
    S_h = Ydisp - C_m_d
    S_h_total = float(S_h.sum())
    # M2.8：家庭净金融资产 F_h = A_h − D_h 闭合：F_next = F_prev + S_h − erosion。
    # 正储蓄先偿债、有余则积累资产；负储蓄先动用资产、不足再增加债务（二者不并存）。
    if S_h_total >= 0.0:
        repay = min(state.household_debt, S_h_total)
        debt_next = state.household_debt - repay
        assets_pre = state.household_assets + (S_h_total - repay)
    else:
        draw = min(state.household_assets, -S_h_total)
        assets_pre = state.household_assets - draw
        debt_next = state.household_debt + (-S_h_total - draw)
    # repressed inflation：固定价格下持续超额需求（D/Y_market > 1）造成强制储蓄，
    # 同时对居民货币资产征隐性通胀税（侵蚀率 = coef × 超额需求缺口，C 级一般先验），
    # 侵蚀部分作为 seigniorage 计入政府 S_gov（保持部门闭合）。
    D_total = float(np.sum(D))
    Y_mkt_total = max(float(np.sum(Y_market)), 1e-12)
    excess_gap = max(0.0, D_total / Y_mkt_total - 1.0)
    erosion_rate = min(0.5, float(rb.household_asset_erosion_coef) * excess_gap)
    erosion_h = erosion_rate * max(assets_pre, 0.0)
    assets_next = assets_pre - erosion_h
    T_direct = float(T_direct_d.sum())
    T_t = T_direct + T_tc + T_A_val
    Def = G_val + Tr_total + r_debt * state.B - T_t - interest_h - erosion_h
    B_next = state.B + Def
    S_f_gross = float(ctx["ret_eff"]) * NOS_pay + float(DEP.sum())
    S_gov = T_t - G_val - Tr_total - r_debt * state.B + interest_h + erosion_h
    W_bar = w_bar_new
    H = 13.0 * float(p["h_base"]) * phi_t * E_f_curr

    # ---- Step 11: 资本/资源/下一期状态
    D_inv_val_new = float(np.dot(p_new, D_inv))
    iota = I_val / D_inv_val_new if D_inv_val_new > 1e-12 else 0.0
    I_C_real = np.maximum(0.0, iota * I_C_des)
    I_A_real = np.maximum(0.0, iota * I_A_des)
    KC_next = (1.0 - delta_C) * state.KC + I_C_real
    KA_next = (1.0 - delta_A) * state.KA + I_A_real
    resource_intensity = np.asarray(rb.resource_intensity, float)
    res_eff = float(np.exp(-float(rb.resource_efficiency_gain_annual) * (t / 4.0)))
    R_next = max(0.0, state.R_stock - float(np.dot(resource_intensity * res_eff, Y_f)))
    alpha_next = np.clip(1.0 - (1.0 - state.alpha) * (1.0 + nu_t), 1e-6, 1.0 - 1e-6)

    # ---- Step 12: checks + next state
    E_next_for_check = float(L_next.sum())
    q = dict(
        Pop_next=Pop_next, E_f=E_f_curr, E_f_next=E_next_for_check, P=state.P, P_next=P_next,
        U=state.U, U_next=U_next, NLF=state.NLF, NLF_next=NLF_next,
        LF_next=LF_next, LFPR_next=LFPR_next, U_o=state.U_o,
        L=state.L, L_next=L_next, S=S, H_hire=H_hire, S_to_P=S_to_P, S_to_U=S_to_U,
        m_U=m_U, m_P=m_P, m_N=m_N, m_new=m_new, T_stock=T_stock_t,
        Y=Y_f, Yact=Yact_f, Yd=Yd_f, u=u_cap, xi=xi_f, ED=ED_f,
        Y_market=Y_market, Y_real_total=Y_real_total, xi_total=xi_total,
        C_req=C_req, G_req=G_req, D_inv=D_inv, Cr=C_real, Gr=G_real, NXr=NX_real,
        I_real=I_real, W=W_i, GOS=GOS, T_A=T_A_i, p=p_new, ad=ad_t, alpha=state.alpha,
        Ydisp=Ydisp, C_m=C_m_d, S_h=S_h, B_next=B_next, B_prev=state.B, Def=Def,
        S_f_gross=S_f_gross, S_gov=S_gov,
        household_debt_next=debt_next, household_debt_prev=state.household_debt,
        household_assets_next=assets_next, household_assets_prev=state.household_assets,
        interest_h=interest_h, asset_interest=asset_interest_h, erosion=erosion_h,
        KC_next=KC_next, KA_next=KA_next, KC=state.KC, KA=state.KA,
        I_C_real=I_C_real, I_A_real=I_A_real, delta_C=delta_C, delta_A=delta_A,
        Y_market_val=Y_market_val, Y_total_val=Y_total_val,
        C_own_val=C_own_eff_val, NX_val=NX_val,
        H=H, h_base=float(p["h_base"]), phi=phi_t,
        CPI=float(np.sum(np.asarray(d.tax.omega_CPI, float) * (1.0 + tau_c_t) * p_new)),
        omega_CPI=np.asarray(d.tax.omega_CPI, float), tau_c=tau_c_t,
        T_d=T_direct_d, T_direct=T_direct, Tr_d=Tr_d, Tr_total=Tr_total,
        Yp=Yp, Qm_eff=Qm_eff, C_own=C_own_eff, R_next=R_next,
    )
    ch = _checks_realism(q)
    if any(not c.ok for c in ch):
        raise InvariantViolation(ch, t)

    next_state = RealismState(
        L=L_next, w=w_new, KC=KC_next, KA=KA_next, p=p_new, ad_prev=ad_t,
        alpha=alpha_next, B=B_next, Ydisp_prev=Ydisp, Pop=Pop_next, P=P_next,
        U=U_next, NLF=NLF_next, U_o=U_o_next, T_stock=T_stock_t, T_band=T_band_t,
        w_bar_prev=W_bar, w_trend=w_trend_new, prod_smooth=prod_new,
        labor_share_prev=W_total / max(Y_f_val, 1e-12), u_formal_prev=U_next / max(E_next + U_next, 1e-12),
        Y_f_prev=Y_f.copy(), Y_demand_prev=Yd_f.copy(),
        Y_expect=0.94 * state.Y_expect + 0.06 * Y_f,
        Y_total_prev_val=Y_total_val, R_stock=R_next, tau_c_prev=tau_c_t,
        sep_backlog=sep_backlog_next,
        fiscal_mult_prev=fiscal_mult, deficit_ratio_prev=Def / max(Y_total_val, 1e-12),
        t_w_eff_prev=t_w_eff, household_debt=debt_next,
        interest_h_d_prev=interest_h_d, household_assets=assets_next,
        interest_a_d_prev=asset_interest_d,
    )
    rec = {
        "Y": Y_f, "Yact": Yact_f, "Yd": Yd_f, "u": u_cap, "xi": xi_f, "ED": ED_f,
        "Cr": C_real, "Gr": G_real, "NXr": NX_real, "W": W_i, "GOS": GOS,
        "p": p_new, "ad": ad_t, "A": ev["A"], "H": np.array([H]),
        "G_plan": np.array([G_share_val]), "G_impl": np.array([G_val]),
        # 报告口径统一为期末存量/比率（与当期流量 Y/Def 对齐）
        "unemployment_rate": np.array([U_next / max(E_next_for_check + U_next, 1e-12)]),
        "labor_share": np.array([W_total / max(Y_f_val, 1e-12)]),
        "deficit_to_gdp": np.array([Def / max(Y_total_val, 1e-12)]),
        "capital_share": np.array([float(GOS.sum()) / max(Y_f_val, 1e-12)]),
        "Ydisp": Ydisp, "C_m_total": np.array([float(C_m_d.sum())]),
        "S_h_total": np.array([float(S_h.sum())]),
        "household_debt": np.array([debt_next]),
        "household_debt_to_gdp": np.array([debt_next / max(Y_total_val, 1e-12)]),
        "interest_h_total": np.array([interest_h]),
        "household_assets": np.array([assets_next]),
        "household_assets_to_gdp": np.array([assets_next / max(Y_total_val, 1e-12)]),
        "interest_a_total": np.array([asset_interest_h]),
        "erosion_h_total": np.array([erosion_h]),
        "excess_demand_gap": np.array([excess_gap]),
        "T_stock": np.array([T_stock_t]), "w_bar": np.array([W_bar]),
        "L_ind": state.L.sum(axis=1), "H_ind": 13.0 * float(p["h_base"]) * phi_t * state.L.sum(axis=1),
        "Y_market": Y_market, "Y_market_val": np.array([Y_market_val]),
        "I_real": I_real, "D_inv": D_inv, "C_req": C_req, "G_req": G_req,
        "Ylab_target": Y_lab_target, "xi_total": xi_total,
        "Y_total": np.array([Y_total_val]), "Y_peasant": np.array([Yp_val]),
        "Y_peasant_q": np.array([Yp]), "C_own": np.array([C_own_eff_val]),
        "P": np.array([P_next]), "U": np.array([U_next]), "NLF": np.array([NLF_next]),
        "E_formal": np.array([E_next_for_check]), "Pop": np.array([Pop_next]),
        "peasant_share": np.array([P_next / max(Pop_next, 1e-12)]),
        "Qm": np.array([Qm_eff]), "w_peasant": np.array([p_ag_new * Yp / max(state.P, 1e-12) if state.P > 0 else 0.0]),
        "reservation_wage": np.array([reservation_wage]),
        "R_stock": np.array([R_next]), "R_ratio": np.array([R_ratio]),
        "debt_to_gdp": np.array([B_next / max(Y_total_val, 1e-12)]),
        "K_end": KC_next.copy(), "KA_end": KA_next.copy(),
        "res_log": np.array([res_log]),
        "Y_f_val": np.array([Y_f_val]), "Y_total_val": np.array([Y_total_val]),
        "w_trend": np.array([w_trend_new]), "prod": np.array([prod_t]),
    }
    diag = {"Y_val": Y_total_val, "Y_f_val": Y_f_val, "Def": Def,
            "def_ratio": Def / max(Y_total_val, 1e-12), "B_next": B_next}
    return next_state, rec, ch, diag


def plausibility_gates(rows: list[dict]) -> dict:
    """对长程轨迹做社会科学/会计合理性门禁（不是对现实历史轨迹的拟合检验）。

    严格性：空行、缺少必需指标、或任一值为 NaN/Inf 都判为失败（不能被空列表绕过）。
    返回 {name: {"pass": bool, "value": ..., "criterion": ...}}。
    """
    if not rows:
        return {"all_pass": False, "error": {"pass": False, "value": None,
                                              "criterion": "non-empty rows required"}}

    def _vals(*keys):
        # 只有所有行都有同一指标键、且全部为有限数值时才返回；否则返回空 -> 门禁失败
        for k in keys:
            if all(k in r for r in rows):
                vals = []
                for r in rows:
                    try:
                        v = float(r[k])
                    except (TypeError, ValueError):
                        return []
                    if not np.isfinite(v):
                        return []
                    vals.append(v)
                return vals
        return []

    u = _vals("unemployment_rate", "u")
    ls = _vals("labor_share", "ls")
    d = _vals("deficit_to_gdp", "defr")
    by = _vals("debt_to_gdp", "B_over_Y", "BY")
    hd = _vals("household_debt_to_gdp")
    R = _vals("resource_ratio", "R")
    Y = _vals("Y_total", "Ytotal")
    gates = {}

    def add(name, vals, ok, crit):
        gates[name] = {"pass": bool(ok), "value": (None if not vals else
                      {"min": float(min(vals)), "max": float(max(vals)), "last": float(vals[-1])}),
                      "criterion": crit}
    def _in(vals, lo, hi):
        return bool(vals) and min(vals) >= lo and max(vals) <= hi

    add("unemployment_bounded", u, _in(u, 0.0, 0.25), "0 <= u <= 0.25")
    add("labor_share_bounded", ls, _in(ls, 0.35, 0.75), "0.35 <= labor_share <= 0.75")
    add("fiscal_deficit_bounded", d,
        bool(d) and max(abs(x) for x in d) <= 0.15, "|deficit/GDP| <= 0.15")
    add("debt_ratio_bounded", by,
        bool(by) and max(abs(x) for x in by) <= 1.5, "|debt/GDP| <= 1.5")
    add("household_debt_bounded", hd, _in(hd, 0.0, 1.5),
        "0 <= household_debt/GDP <= 1.5")
    add("resource_not_exhausted", R, _in(R, 0.10, 1.0000001),
        "resource_ratio >= 0.10 (at least 10% stock remains)")
    add("output_positive", Y, bool(Y) and min(Y) > 0.0, "Y_total > 0")
    # 长期实际 GDP 年均增速不超过 8%（人口转型 + TFP 递减下的合理上界）
    growth = None
    if len(Y) >= 2 and Y[0] > 0 and Y[-1] > 0:
        years = float(max((rows[-1].get("year", 0) - rows[0].get("year", 0)), 0))
        if years <= 0:
            years = max(len(Y) / 4.0, 1.0)
        growth = (Y[-1] / Y[0]) ** (1.0 / years) - 1.0
    gates["long_run_growth_bounded"] = {
        "pass": growth is not None and (-0.05 <= growth <= 0.08),
        "value": growth, "criterion": "-5%/yr <= real GDP growth <= 8%/yr"}
    gates["all_pass"] = all(v.get("pass", False) for k, v in gates.items() if k != "all_pass")
    return gates


def run_realistic(pack: Pack, scenario: Scenario, *, _max_years: int | None = None) -> RunResult:
    if pack.data.realism is None:
        raise ValueError("realism layer requires pack.data.realism")
    validate_pack(pack)
    validate_scenario(scenario, pack, engine="meso")
    state, ctx = _initial_state_realism(pack, scenario)
    T = ctx["T"] if _max_years is None else min(ctx["T"], 4 * int(_max_years))
    rec: dict[str, list] = defaultdict(list)
    checks_all: list[tuple[int, list[Check]]] = []
    quarters: list[int] = []
    cur = state
    for t in range(T):
        quarters.append((ctx["start"] + t // 4) * 4 + (t % 4))
        controls = {"tax_mult": 1.0, "cons_add": 0.0, "cut": 1.0}
        ns, r_t, ch, diag = _quarter_eval_realism(cur, ctx, t, controls)
        for k, val in r_t.items():
            arr = np.asarray(val, float)
            if arr.ndim >= 2:
                rec[k].append(arr.reshape(-1))
            elif arr.ndim == 1:
                rec[k].append(arr)
            else:
                rec[k].append(np.array([float(arr)]))
        checks_all.append((t, ch))
        cur = ns
    cfg = resolved_config(pack, scenario, None)
    meta = {"config_hash": config_hash(cfg), "resolved_config": cfg, "seed": scenario.seed,
            "ablation": None, "n_quarters": T, "engine": "meso_realism",
            "warnings": []}
    series = {k: np.stack(v) for k, v in rec.items()}
    # 把合理性门禁写入 meta，供 CLI/报告/测试统一读取（不改变运行结果）
    gate_rows = []
    for i in range(T):
        gate_rows.append({
            "year": ctx["start"] + i // 4,
            "Y_total": float(series["Y_total"][i, 0]),
            "unemployment_rate": float(series["unemployment_rate"][i, 0]),
            "labor_share": float(series["labor_share"][i, 0]),
            "deficit_to_gdp": float(series["deficit_to_gdp"][i, 0]),
            "debt_to_gdp": float(series["debt_to_gdp"][i, 0]),
            "household_debt_to_gdp": float(series["household_debt_to_gdp"][i, 0]),
            "resource_ratio": float(series["R_ratio"][i, 0]),
        })
    meta["plausibility"] = plausibility_gates(gate_rows)
    from socsim.theory_v02 import compute_theory_accounts
    # 理论 v0.2 用正式部门 Y/W/GOS（避免把小农自给产出计入正式劳动价值）
    meta["theory_v02"] = compute_theory_accounts(pack, series)
    return RunResult(pack.meta.name, scenario.name, quarters, series, checks_all, meta)
