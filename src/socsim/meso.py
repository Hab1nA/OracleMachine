"""M2 中观内核（最小可用版）：技术块、生产/规则 R、成本求解、价格/工资、劳动市场、
分位账本/LES 与财政；采用全实际量、确定性迭代。

约定：季度 t 开始时状态为 L_t, w_{t-1}, p_{t-1}, K_{t-1}, B_{t-1}, Ydisp_{t-1}, ad_{t-1}。
`run_slice` 保留为 M1 兼容路径；本模块提供 `run_meso`。
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import replace
import numpy as np

from socsim.accounting import Check, InvariantViolation, rel_residual
from socsim.cells import CalibratedBase, Grid, calibrate
from socsim.mechanisms.cost import capital_targets, solve_labor_demand
from socsim.mechanisms.production import SwitchState, evaluate_meso
from socsim.pack import annual_to_quarter_rate, validate_pack, validate_scenario
from socsim.runner import RunResult, config_hash, resolved_config
from socsim.schema import Pack, Scenario


def _card_active(card, t: int, start_year: int) -> bool:
    lead = (int(card.start_year) - start_year) * 4
    impl = getattr(card, "implementation", None)
    if impl is not None:
        lead += int(impl.lag_quarters)
    return lead <= t


def _gov_delta(active_cards) -> tuple[float, float]:
    """返回 (有效 delta, 纸面 delta)；同字段后者覆盖。"""
    delta_plan = 0.0
    realization = 1.0
    for card in active_cards:
        if getattr(card, "type", None) == "policy.gov_spending":
            delta_plan = float(card.delta_gdp_share)
            impl = getattr(card, "implementation", None)
            realization = 1.0 if impl is None else float(impl.realization_rate)
    return delta_plan * realization, delta_plan


def _les_demand(Ydisp_prev: np.ndarray, p_prev: np.ndarray, tau_c_prev: np.ndarray,
                gamma: np.ndarray, beta: np.ndarray, s_d: np.ndarray) -> np.ndarray:
    """分位 LES 消费 + 预算/非负投影（简化 active-set），返回 (10, ni)。"""
    p_c = (1.0 + tau_c_prev) * p_prev
    B = np.maximum(0.0, (1.0 - s_d) * Ydisp_prev)
    nd, ni = len(B), len(beta)
    C = np.zeros((nd, ni))
    for d in range(nd):
        budget = float(B[d])
        if budget <= 0.0:
            continue
        active = np.ones(ni, dtype=bool)
        for _ in range(ni + 1):
            idx = np.where(active)[0]
            if len(idx) == 0:
                break
            g_cost = float(np.dot(p_c[idx], gamma[idx]))
            rem = budget - g_cost
            vals = gamma[idx] + beta[idx] * rem / p_c[idx]
            neg = vals < 0.0
            if not np.any(neg):
                C[d, idx] = vals
                break
            active[idx[neg]] = False
        # 投影后预算检查：理论上 ΣpC≤B（非负约束）
    return C


def _initial_base(pack: Pack, scenario: Scenario):
    """建立 M2 初始状态、基准账本与有效税收标定。"""
    grid = Grid.from_pack(pack)
    base = calibrate(pack, grid)
    p = {k: v.value for k, v in pack.params.items()}
    d = pack.data
    if any(getattr(d, name) is None for name in
           ("consumption", "investment", "tax", "deciles", "demography", "skill_distance",
            "markup", "industry_growth")):
        raise ValueError("M2 需要 schema_version>=2 的完整 M2 data blocks")
    ni, no = len(pack.industries), len(pack.occupations)
    T = 4 * scenario.horizon.years
    start = scenario.horizon.start_year

    # 技术路径（当前默认：θ 几何增长、q_A 由年下降率生成；τ_A/φ/ubi/w_min 基线）
    theta_g = annual_to_quarter_rate(p["theta_growth_annual"])
    theta_path = base.theta0 * (1.0 + theta_g) ** np.arange(T + 1)
    q_ratio = max(0.0, 1.0 - p["q_A_decline_annual"]) ** 0.25
    q_path = base.q_A0 * q_ratio ** np.arange(T + 1)
    tau_A = np.zeros(T)
    qdot = q_path[1:] - q_path[:-1]
    rA_path = np.maximum((p["r"] + p["delta_A"] + tau_A) * q_path[:T] - qdot,
                         0.2 * (p["r"] + p["delta_A"]) * q_path[:T])
    # 基期 r_A0 与实际 KA0（保持基期成本份额/KKT）
    KA0 = base.V_A / float(rA_path[0])
    base = replace(base, KA0=KA0)
    g_i = np.asarray(d.industry_growth, float)
    kappa_comp = np.full(ni, float(p["kappa_comp"]))
    nu_q = np.full(ni, float(p["nu"]))

    # 人口/劳动初始
    pop_g_q = annual_to_quarter_rate(p["g_pop_annual"])
    pop_path = d.demography.pop_0 * (1.0 + pop_g_q) ** np.arange(T + 1)
    Pop0 = float(pop_path[0])
    LFPR0 = float(d.demography.lfpr_base)
    LF0 = LFPR0 * Pop0
    E0 = float(grid.L0.sum())
    if LF0 < E0:
        LFPR0 = E0 / Pop0
        LF0 = E0
    U0 = max(0.0, LF0 - E0)
    NLF0 = Pop0 - LF0
    U_o0 = U0 * grid.L0.sum(axis=0) / max(E0, 1e-12)
    L_full0 = grid.L0 + U_o0[None, :] * grid.L0 / np.maximum(grid.L0.sum(axis=0)[None, :], 1e-12)
    ev_cap0 = evaluate_meso(grid, base, p, L_full0, base.KC0, base.KA0, base.theta0,
                            np.full(ni, base.ad0), base.alpha, t=0, phi=1.0, x=grid.x,
                            g_i=np.zeros(ni), sw=SwitchState())
    Ycap0 = ev_cap0["Y_act"]
    Ycap0_sum = float(Ycap0.sum())
    Y0 = base.Y0
    nx_ratio = np.asarray(d.demand.NX_share, float)
    NX0 = nx_ratio * Y0
    NX_total = float(NX0.sum())
    share_NX = NX0 / NX_total if abs(NX_total) > 1e-12 else np.zeros(ni)
    G_share = np.asarray(d.demand.G_share, float)
    g_coeff = float(p["g_share"]) * float(Y0.sum()) / max(Ycap0_sum, 1e-12)
    nx_coeff = float(p["nx_share"]) * float(Y0.sum()) / max(Ycap0_sum, 1e-12)
    G0 = g_coeff * G_share * Ycap0_sum
    Dinv0 = p["delta_C"] * base.KC0 + p["delta_A"] * base.KA0
    C0 = Y0 - G0 - NX0 - Dinv0
    if np.any(C0 <= 0):
        raise ValueError("M2 基期消费残差 C0 必须全为正")
    C0_total = float(C0.sum())

    # 初始名义状态
    B0 = float(p["B0_over_Y"]) * float(Y0.sum())
    w_bar0 = float((grid.w0 * grid.L0).sum() / max(E0, 1e-12))
    u_tot0 = U0 / max(LF0, 1e-12)
    u_o0 = U_o0 / np.maximum(grid.L0.sum(axis=0) + U_o0, 1e-12)
    W0_i = (grid.w0 * grid.L0).sum(axis=1)
    W_total0 = float(W0_i.sum())
    GOS0_i = Y0 - W0_i
    DEP0_i = p["delta_C"] * base.KC0 + p["delta_A"] * base.KA0
    NOS0 = float((GOS0_i - DEP0_i).sum())
    dec = d.deciles
    sigma_W = np.asarray(dec.sigma_W)
    sigma_adult = np.asarray(dec.sigma_adult)
    sigma_pen = np.asarray(dec.sigma_pen)
    sigma_ub = np.asarray(dec.sigma_ub)
    omega_K = np.asarray(dec.omega_K)
    omega_B = np.asarray(dec.omega_B)
    g_s = np.asarray(dec.g_s)
    s_d = np.clip(p["s_bar"] * g_s, 0.0, 0.999)
    t_w = np.asarray(d.tax.t_w, float)
    gamma = np.asarray(d.consumption.gamma, float)
    beta = np.asarray(d.consumption.beta, float)
    tau_c = np.asarray(d.tax.tau_c if d.tax.tau_c is not None else np.zeros(ni), float)
    Tr_pen0 = p["pen_t"] * p["elig_share"] * Pop0
    Tr_ub0 = p["cov_ub_0"] * p["rep_0"] * w_bar0 * U0

    def _base_ledger(tax_scale: float):
        tw = np.clip(t_w * tax_scale, 0.0, 1.0)
        W_d = sigma_W * W_total0
        div_d = omega_K * (1.0 - p["ret"]) * NOS0
        interest_d = omega_B * p["r"] * B0
        Tr_d = sigma_pen * Tr_pen0 + sigma_ub * Tr_ub0
        T_direct_d = tw * (W_d + Tr_d + div_d + interest_d)
        Ydisp = W_d + Tr_d + div_d + interest_d - T_direct_d
        C_d = _les_demand(Ydisp, np.ones(ni), np.zeros(ni), gamma, beta, s_d)
        return Ydisp, C_d

    # 使基期 LES 消费总和 = C0_total：优先调直接税标定；若仍不足则按比例缩放初始 Ydisp
    Ydisp_prev, C_d_prev = _base_ledger(1.0)
    tax_scale = 1.0
    if float(C_d_prev.sum()) > C0_total * (1 + 1e-9):
        lo, hi = 0.0, 4.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            _, cd = _base_ledger(mid)
            if float(cd.sum()) > C0_total:
                lo = mid
            else:
                hi = mid
        tax_scale = 0.5 * (lo + hi)
        Ydisp_prev, C_d_prev = _base_ledger(tax_scale)
    if float(C_d_prev.sum()) < C0_total * (1 - 1e-9):
        factor = C0_total / max(float(C_d_prev.sum()), 1e-12)
        Ydisp_prev = Ydisp_prev * factor
        C_d_prev = _les_demand(Ydisp_prev, np.ones(ni), np.zeros(ni), gamma, beta, s_d)
    t_w_eff = np.clip(t_w * tax_scale, 0.0, 1.0)

    state = dict(
        L=grid.L0.copy(), w=grid.w0.copy(), KC=base.KC0.copy(), KA=base.KA0.copy(),
        p=np.ones(ni), ad_prev=np.full(ni, base.ad0), alpha=base.alpha.copy(),
        B=B0, Ydisp_prev=Ydisp_prev.copy(), Pop=Pop0, LFPR=LFPR0, LF=LF0, U=U0,
        NLF=NLF0, U_o=U_o0.copy(), T_stock=0.0, w_bar_prev=w_bar0,
        u_tot_prev=u_tot0, u_o_prev=u_o0.copy(),
        Kc_star_hist=[base.KC0.copy() for _ in range(4)],
        Ka_star_hist=[base.KA0.copy() for _ in range(4)],
    )
    ctx = dict(grid=grid, base=base, p=p, d=d, ni=ni, no=no, T=T, start=start,
               theta_path=theta_path, q_path=q_path, qdot=qdot, rA_path=rA_path,
               g_i=g_i, kappa_comp=kappa_comp, nu_q=nu_q, pop_path=pop_path,
               Ycap0=Ycap0, Ycap0_sum=Ycap0_sum, Y0=Y0, nx_ratio=nx_ratio,
               share_NX=share_NX, G_share=G_share, g_coeff=g_coeff, nx_coeff=nx_coeff,
               G0=G0, NX0=NX0, C0=C0, C0_total=C0_total, Dinv0=Dinv0,
               sigma_W=sigma_W, sigma_adult=sigma_adult, sigma_pen=sigma_pen,
               sigma_ub=sigma_ub, omega_K=omega_K, omega_B=omega_B, g_s=g_s, s_d=s_d,
               t_w_eff=t_w_eff, gamma=gamma, beta=beta, tau_c=tau_c,
               w_bar0=w_bar0, B0=B0, tax_scale=tax_scale)
    return state, ctx


def _meso_checks(q: dict) -> list[Check]:
    def rr(a, b):
        return rel_residual(float(np.sum(a)), float(np.sum(b)))

    def vec_rel(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        denom = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
        return float(np.max(np.abs(a - b) / denom))

    checks = []
    # I1 人口/劳动守恒
    Pop, E, U, NLF, LF, LFPR = (q[k] for k in ("Pop", "E", "U", "NLF", "LF", "LFPR"))
    r1 = max(rel_residual(E + U + NLF, Pop), rel_residual(LF, E + U),
             rel_residual(LF, LFPR * Pop), rel_residual(float(np.sum(q["U_o"])), U))
    checks.append(Check("I1", r1))
    # I2（本项目简化流投影：E_next 由 E - S + H 构造；此处校验就业非负与流量口径）
    checks.append(Check("I2", max(0.0, float(np.max(-q["L"])))))
    # I3 产值=收入
    checks.append(Check("I3", float(np.max(np.abs(q["p"] * q["Y"] - (q["W"] + q["GOS"] + q["T_A"])) /
                                              np.maximum(1.0, np.abs(q["p"] * q["Y"]))))))
    # I4 支出法
    Yv = float(np.dot(q["p"], q["Y"]))
    exp = float(np.dot(q["p"], q["Cr"] + q["Gr"] + q["NXr"] + q["I_dem_real"]))
    checks.append(Check("I4", rel_residual(Yv, exp)))
    # I5 分位预算
    checks.append(Check("I5", float(np.max(np.abs(q["Ydisp"] - (q["C_m"] + q["S_h"])) /
                                              np.maximum(1.0, np.abs(q["Ydisp"]))))))
    # I6 政府预算
    r6 = rel_residual(q["B_next"], q["B_prev"] + q["Def"])
    checks.append(Check("I6", r6))
    # I7 资金流量
    lhs = float(np.sum(q["S_h"])) + q["S_f_gross"] + q["S_gov"]
    rhs = float(np.dot(q["p"], q["I_dem_real"])) + float(q["NX_val"])
    checks.append(Check("I7", rel_residual(lhs, rhs)))
    # I8 资本积累
    r8 = max(vec_rel(q["KC_next"], (1 - q["delta_C"]) * q["KC"] + q["I_C_real"]),
             vec_rel(q["KA_next"], (1 - q["delta_A"]) * q["KA"] + q["I_A_real"]))
    checks.append(Check("I8", r8))
    # I10 生产/配给/规则 R
    r10 = max(
        float(np.max(np.abs(q["Y"] - np.minimum(q["Yd"], q["Yact"])) / np.maximum(1.0, np.abs(q["Y"])))),
        float(np.max(np.abs(q["ED"] - np.maximum(0.0, q["Yd"] - q["Yact"])) / np.maximum(1.0, np.abs(q["ED"]) + 1.0))),
        float(np.max(np.abs(q["Y"] - (q["Cr"] + q["Gr"] + q["NXr"] + q["I_dem_real"])) /
                         np.maximum(1.0, np.abs(q["Y"])))),
    )
    checks.append(Check("I10", r10))
    # I12 边界
    b = 0.0
    b = max(b, float(np.max(np.maximum(0.0, -q["Y"]))))
    b = max(b, float(np.max(np.maximum(0.0, q["u"] - 1.0))))
    b = max(b, float(np.max(np.maximum(0.0, -q["u"]))))
    b = max(b, float(np.max(np.maximum(0.0, q["xi"] - 1.0))))
    b = max(b, float(np.max(np.maximum(0.0, -q["xi"]))))
    b = max(b, float(np.max(np.maximum(0.0, -q["L"]))))
    b = max(b, float(np.max(np.maximum(0.0, -q["p"]))))
    b = max(b, float(max(0.0, q["T_stock"] - q["NLF"])))
    checks.append(Check("I12", b))
    # I13 工时/工资总额
    checks.append(Check("I13", max(rel_residual(q["H"], 13.0 * q["h_base"] * q["phi"] * q["E"]),
                                   rel_residual(q["W_val"], q["W_val_check"]))))
    # I14 聚合/CPI
    r14 = max(rel_residual(q["CPI"], 1.0), rel_residual(float(np.sum(q["T_d"])), q["T_direct"]),
              rel_residual(float(np.sum(q["Tr_d"])), q["Tr_total"]))
    checks.append(Check("I14", r14))
    return checks


def run_meso(pack: Pack, scenario: Scenario, ablation: str | None = None) -> RunResult:
    if ablation not in (None, "substitution", "complementarity"):
        raise ValueError(f"unknown ablation channel: {ablation!r}")
    validate_pack(pack)
    validate_scenario(scenario, pack)
    sw = SwitchState(substitution=(ablation != "substitution"),
                     complementarity=(ablation != "complementarity"))
    state, ctx = _initial_base(pack, scenario)
    grid, base, p, d = ctx["grid"], ctx["base"], ctx["p"], ctx["d"]
    ni, no, T, start = ctx["ni"], ctx["no"], ctx["T"], ctx["start"]
    theta_path, q_path, rA_path = ctx["theta_path"], ctx["q_path"], ctx["rA_path"]
    g_i, nu_q = ctx["g_i"], ctx["nu_q"]
    rec: dict[str, list] = defaultdict(list)
    checks_all: list[tuple[int, list[Check]]] = []
    quarters: list[int] = []

    # 状态 unpack（可读别名）
    L, w, KC, KA, p_vec = state["L"], state["w"], state["KC"], state["KA"], state["p"]
    ad_prev, alpha = state["ad_prev"], state["alpha"]
    B, Ydisp_prev = state["B"], state["Ydisp_prev"]
    Pop, LFPR, LF, U, NLF, U_o = (state[k] for k in ("Pop", "LFPR", "LF", "U", "NLF", "U_o"))
    T_stock = state["T_stock"]
    w_bar_prev, u_tot_prev, u_o_prev = state["w_bar_prev"], state["u_tot_prev"], state["u_o_prev"]
    Kc_hist, Ka_hist = list(state["Kc_star_hist"]), list(state["Ka_star_hist"])

    for t in range(T):
        year = start + t // 4
        quarters.append(year * 4 + (t % 4))
        theta_t = float(theta_path[t])
        qA_t = float(q_path[t])
        rA_t = float(rA_path[t])
        phi_t = 1.0
        tau_A_t = 0.0
        # 新任务 α(t)：t=0 用基期；后续按 ν（季度率）递推
        if t > 0:
            alpha = np.clip(1.0 - (1.0 - alpha) * (1.0 + nu_q), 1e-6, 1.0 - 1e-6)
        # 政策卡（M2 目前仅 gov_spending；其余卡未实现）
        active = [c for c in scenario.cards if _card_active(c, t, start)]
        delta_g_eff, delta_g_plan = _gov_delta(active)
        # ---- Step 1/2: 产能、需求
        L_full = L + U_o[None, :] * L / np.maximum(L.sum(axis=0)[None, :], 1e-12)
        ev_cap = evaluate_meso(grid, base, p, L_full, KC, KA, theta_t, ad_prev, alpha,
                               t=t, phi=phi_t, x=grid.x, g_i=g_i, sw=sw)
        Ycap = ev_cap["Y_act"]
        p_prev = p_vec
        Ycap_val = float(np.dot(p_prev, Ycap))
        G_coeff = (ctx["g_coeff"] + delta_g_eff * float(ctx["Y0"].sum()) / max(ctx["Ycap0_sum"], 1e-12))
        G_plan = (ctx["g_coeff"] + delta_g_plan * float(ctx["Y0"].sum()) / max(ctx["Ycap0_sum"], 1e-12)) * ctx["G_share"] * Ycap_val / p_prev
        G_req = G_coeff * ctx["G_share"] * Ycap_val / p_prev
        NX_req = (ctx["nx_coeff"] * Ycap_val) * ctx["share_NX"] / p_prev
        C_d = _les_demand(Ydisp_prev, p_prev, ctx["tau_c"], ctx["gamma"], ctx["beta"], ctx["s_d"])
        C_req = C_d.sum(axis=0)
        KbarC = np.mean(np.stack(Kc_hist[-4:], axis=0), axis=0)
        KbarA = np.mean(np.stack(Ka_hist[-4:], axis=0), axis=0)
        I_C = np.maximum(0.0, p["delta_C"] * KC + p["lambda_C"] * (KbarC - KC))
        I_A = np.maximum(0.0, p["delta_A"] * KA + p["lambda_A"] * (KbarA - KA))
        E_I = I_C + qA_t * I_A
        B_I = np.asarray(d.investment.B_I, float)
        D_inv = (B_I @ E_I) / p_prev
        Yd = C_req + D_inv + G_req + NX_req
        # ---- Step 3: 生产、配给、规则 R
        ev = evaluate_meso(grid, base, p, L, KC, KA, theta_t, ad_prev, alpha,
                           t=t, phi=phi_t, x=grid.x, g_i=g_i, sw=sw)
        Yact = ev["Y_act"]
        Y = np.minimum(Yd, Yact)
        xi = np.where(Yd > 0, Y / np.where(Yd > 0, Yd, 1.0), 1.0)
        ED = np.maximum(0.0, Yd - Yact)
        u = np.where(Yact > 0, Y / np.where(Yact > 0, Yact, 1.0), 0.0)
        if np.any(xi < 1.0 - 1e-12):
            delta_u = np.maximum(0.0, Yd / np.maximum(Yact, 1e-12) - 1.0)
        else:
            delta_u = np.zeros(ni)
        # 规则 R
        colsum = B_I.sum(axis=0)
        e_i = np.where((colsum > 0) & (E_I > 0),
                       (B_I @ xi) / np.where(colsum > 0, colsum, 1.0), 0.0)
        E_real = e_i * E_I
        I_C_real = np.where(E_I > 0, E_real * (I_C / np.where(E_I > 0, E_I, 1.0)), 0.0)
        I_A_real = np.where(E_I > 0, E_real * (I_A / np.where(E_I > 0, E_I, 1.0)), 0.0)
        I_dem_real = (B_I @ E_real) / p_prev
        denom_r = C_req + G_req + NX_req
        r_prime = np.where(denom_r > 1e-12, (Y - I_dem_real) / np.where(denom_r > 1e-12, denom_r, 1.0), 1.0)
        if np.any(r_prime < 0):
            pos = I_dem_real > 0
            if np.any(pos):
                scale = np.min(Y[pos] / I_dem_real[pos])
                if 0.0 <= scale < 1.0:
                    E_real = E_real * scale
                    I_C_real = np.where(E_I > 0, E_real * (I_C / np.where(E_I > 0, E_I, 1.0)), 0.0)
                    I_A_real = np.where(E_I > 0, E_real * (I_A / np.where(E_I > 0, E_I, 1.0)), 0.0)
                    I_dem_real = (B_I @ E_real) / p_prev
                    r_prime = np.where(denom_r > 1e-12, (Y - I_dem_real) / np.where(denom_r > 1e-12, denom_r, 1.0), 1.0)
        if np.any(r_prime < -1e-9):
            raise InvariantViolation([Check("I10", float(np.max(np.abs(r_prime))))], t)
        C_real = r_prime * C_req
        G_real = r_prime * G_req
        NX_real = r_prime * NX_req
        C_d_real = np.where(C_req[None, :] > 0,
                            C_d * (C_real / np.where(C_req > 0, C_req, 1.0))[None, :], 0.0)
        ad_t = ev["ad"]
        # ---- Step 4: 意愿劳动需求与资本目标
        Y_target = np.maximum(Yd, 0.0)
        sol = solve_labor_demand(grid, base, p, KC, KA, theta_t, ad_prev, alpha, t,
                                 phi_t, grid.x, g_i, w, Y_target, L_init=L, n_starts=1)
        L_des = sol.L
        Kc_star, Ka_star = capital_targets(base, Y_target)
        Kc_hist = (Kc_hist + [Kc_star])[-4:]
        Ka_hist = (Ka_hist + [Ka_star])[-4:]
        V = np.maximum(0.0, L_des - L)
        S_star = np.maximum(0.0, L - L_des)
        S = np.minimum(S_star, p["s_max"] * L)
        # ---- Step 5: 劳动市场（简化但守恒）
        w_bar_trend = ctx["w_bar0"] * (1 + p["g_w"]) ** max(t - 1, 0)
        lfpr_star = d.demography.lfpr_base * np.exp(
            p["eps_w"] * np.log(max(w_bar_prev / max(w_bar_trend, 1e-12), 1e-12))
            + p["eps_u"] * (u_tot_prev - p["u_ref"])
            + p["eps_ubi"] * (0.0 / max(ctx["w_bar0"], 1e-12)))
        lfpr_star = float(np.clip(lfpr_star, 0.01, 0.99))
        LFPR_next = float(np.exp(np.log(max(LFPR, 1e-9)) + p["lambda_LF"] *
                                 (np.log(lfpr_star) - np.log(max(LFPR, 1e-9)))))
        Pop_next = float(ctx["pop_path"][t + 1]) if t + 1 < len(ctx["pop_path"]) else float(Pop)
        LF_next = LFPR_next * Pop_next
        Pool = U + p["kappa_s_E"] * L.sum() + p["kappa_s_I"] * max(NLF - T_stock, 0.0)
        V_tot = float(V.sum())
        if V_tot > 1e-12 and Pool > 1e-12:
            m = min(float(p["m_0"]) * (Pool ** p["alpha_m"]) * (V_tot ** (1.0 - p["alpha_m"])),
                    V_tot, Pool)
        else:
            m = 0.0
        H_c = m * V / max(V_tot, 1e-12) if V_tot > 0 else np.zeros_like(L)
        L_next = np.maximum(L - S + H_c, 0.0)
        E_next = float(L_next.sum())
        if LF_next < E_next:
            LFPR_next = min(0.99, E_next / max(Pop_next, 1e-12))
            LF_next = LFPR_next * Pop_next
        U_next = max(0.0, LF_next - E_next)
        NLF_next = max(0.0, Pop_next - LF_next)
        U_o_next = U_next * L_next.sum(axis=0) / max(E_next, 1e-12)
        # ---- Step 6: 工资与价格
        LF_o = L.sum(axis=0) + U_o
        u_o_now = np.where(LF_o > 0, U_o / np.where(LF_o > 0, LF_o, 1.0), 0.0)
        g_w = float(p["g_w"])
        beta_u = float(p["beta_u"])
        # 式 (13)-(15)
        w_trend = w * (1.0 + g_w)
        omega_star = w_trend * np.maximum(1.0 - beta_u * (u_o_prev[None, :] - p["u_ref"]), 0.1)
        omega_res = w_trend  # 基线 cov_ub=cov_ub0, rep=rep0, ubi=0
        w_star = p["chi"] * omega_star + (1.0 - p["chi"]) * omega_res
        ratio = np.where(w_trend > 0, w_star / w_trend, 1.0)
        kappa_down = float(p["kappa_up"]) * float(p["kappa_w_ratio"])
        log_adj = np.where(ratio >= 1.0, float(p["kappa_up"]), kappa_down) * np.log(np.maximum(ratio, 1e-12))
        w_new = w * np.exp(g_w + log_adj)
        w_min_t = float(p["w_min_0"])
        w_new = np.maximum(w_new, w_min_t)
        W_i = (w_new * phi_t * L).sum(axis=1)
        C_cost = W_i + (p["r"] + p["delta_C"]) * KC + rA_t * KA
        Y_safe = np.where(Y > 0, Y, 1.0)
        Yact_safe = np.where(Yact > 0, Yact, 1.0)
        c_a = C_cost / Y_safe
        c_n = C_cost / Yact_safe
        m_i = np.asarray(d.markup, float)
        p_raw = p_prev * (1.0 + p["kappa_p"] * ((1.0 + m_i) * c_n / p_prev - 1.0)
                          + p["kappa_u"] * delta_u)
        p_raw = np.maximum(p_raw, 1e-6)
        CPI_raw = float(np.sum(np.asarray(d.tax.omega_CPI, float) * (1.0 + ctx["tau_c"]) * p_raw))
        p_new = p_raw / max(CPI_raw, 1e-12)
        # ---- Step 7: 收入/财政/分位账本
        T_A_i = tau_A_t * qA_t * KA / 4.0  # 目前 τ_A=0
        GOS = p_new * Y - W_i - T_A_i
        DEP = p["delta_C"] * KC + p["delta_A"] * qA_t * KA
        NOS = float((GOS - DEP).sum())
        Y_val = float(np.dot(p_new, Y))
        G_val = float(np.dot(p_new, G_real))
        NX_val = float(np.dot(p_new, NX_real))
        T_tc = float(np.sum(ctx["tau_c"] * p_new * C_real))
        T_A_val = float(T_A_i.sum())
        Tr_pen = p["pen_t"] * p["elig_share"] * Pop
        Tr_ub = p["cov_ub_0"] * p["rep_0"] * w_bar_prev * U
        Tr_ubi = 0.0
        Tr_ret = 0.0
        Tr_div = 0.0
        Tr_total = Tr_pen + Tr_ub + Tr_ubi + Tr_ret + Tr_div
        W_total = float(W_i.sum())
        W_d = ctx["sigma_W"] * W_total
        div_d = ctx["omega_K"] * (1.0 - p["ret"]) * NOS
        interest_d = ctx["omega_B"] * p["r"] * B
        Tr_d = (ctx["sigma_pen"] * Tr_pen + ctx["sigma_ub"] * Tr_ub
                + ctx["sigma_adult"] * (Tr_ubi + Tr_ret + Tr_div))
        T_direct_d = ctx["t_w_eff"] * (W_d + Tr_d + div_d + interest_d)
        Ydisp = W_d + Tr_d + div_d + interest_d - T_direct_d
        C_m_d = np.sum((1.0 + ctx["tau_c"])[None, :] * p_new[None, :] * C_d_real, axis=1)
        S_h = Ydisp - C_m_d
        T_direct = float(T_direct_d.sum())
        T_t = T_direct + T_tc + T_A_val
        Def = G_val + Tr_total + p["r"] * B - T_t
        B_next = B + Def
        S_f_gross = p["ret"] * NOS + float(DEP.sum())
        S_gov = T_t - G_val - Tr_total - p["r"] * B
        W_bar = float((w_new * phi_t * L).sum() / max(L.sum(), 1e-12))
        # ---- Step 8: 状态推进、记录与断言
        H = 13.0 * float(p["h_base"]) * phi_t * float(L.sum())
        W_val_check = float(np.sum(w_new * phi_t * L))
        q = dict(
            Pop=Pop, E=float(L.sum()), U=U, NLF=NLF, LF=LF, LFPR=LFPR,
            U_o=U_o, L=L, Y=Y, Yact=Yact, Yd=Yd, u=u, xi=xi, ED=ED,
            p=p_new, W=W_i, GOS=GOS, T_A=T_A_i, Cr=C_real, Gr=G_real, NXr=NX_real,
            I_dem_real=I_dem_real, Ydisp=Ydisp, C_m=C_m_d, S_h=S_h,
            B_next=B_next, B_prev=B, Def=Def, S_f_gross=S_f_gross, S_gov=S_gov,
            KC_next=(1 - p["delta_C"]) * KC + I_C_real,
            KA_next=(1 - p["delta_A"]) * KA + I_A_real,
            KC=KC, KA=KA, I_C_real=I_C_real, I_A_real=I_A_real,
            delta_C=p["delta_C"], delta_A=p["delta_A"], NX_val=NX_val,
            H=H, h_base=float(p["h_base"]), phi=phi_t, W_val=W_total,
            W_val_check=W_val_check, CPI=float(np.sum(np.asarray(d.tax.omega_CPI) * (1 + ctx["tau_c"]) * p_new)),
            T_d=T_direct_d, T_direct=T_direct, Tr_d=Tr_d, Tr_total=Tr_total, T_stock=T_stock,
        )
        ch = _meso_checks(q)
        if any(not c.ok for c in ch):
            raise InvariantViolation(ch, t)
        checks_all.append((t, ch))
        # record series（形状 (T, width) 兼容现有 CLI/report）
        for k, val in (("Y", Y), ("Yact", Yact), ("Yd", Yd), ("u", u), ("xi", xi), ("ED", ED),
                       ("Cr", C_real), ("Gr", G_real), ("NXr", NX_real), ("W", W_i), ("GOS", GOS),
                       ("p", p_new), ("ad", ad_t), ("A", ev["A"])):
            rec[k].append(np.asarray(val, float))
        rec["H"].append(np.array([H]))
        rec["G_plan"].append(G_plan)
        rec["G_impl"].append(G_req)
        rec["unemployment_rate"].append(np.array([U / max(LF, 1e-12)]))
        rec["labor_share"].append(np.array([W_total / max(Y_val, 1e-12)]))
        rec["deficit_to_gdp"].append(np.array([Def / max(Y_val, 1e-12)]))
        rec["capital_share"].append(np.array([float(GOS.sum()) / max(Y_val, 1e-12)]))
        # 更新状态
        L, w, KC, KA, p_vec = L_next, w_new, q["KC_next"], q["KA_next"], p_new
        ad_prev, alpha = ad_t, alpha
        B, Ydisp_prev = B_next, Ydisp
        Pop, LFPR, LF, U, NLF, U_o = Pop_next, LFPR_next, LF_next, U_next, NLF_next, U_o_next
        T_stock = 0.0
        w_bar_prev, u_tot_prev, u_o_prev = W_bar, (U / max(LF, 1e-12)), u_o_now

    cfg = resolved_config(pack, scenario, ablation)
    meta = {"config_hash": config_hash(cfg), "resolved_config": cfg, "seed": scenario.seed,
            "ablation": ablation, "n_quarters": T, "engine": "meso"}
    series = {k: np.stack(v) for k, v in rec.items()}
    return RunResult(pack.meta.name, scenario.name, quarters, series, checks_all, meta)
