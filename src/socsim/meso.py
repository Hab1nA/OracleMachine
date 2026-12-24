"""M2 中观内核：技术块、生产/规则 R、短长期联合成本最小化、价格/工资、
完整劳动市场（三源候选池、技能距离、再培训、I2 流量）、分位账本/LES、财政与
整季融资固定点（tax/cut/mixed）、全部 15 类政策卡、6 通道消融。

约定：季度 t 开始时状态为 L_t, w_{t-1}, p_{t-1}, K_{t-1}, B_{t-1}, Ydisp_{t-1}, ad_{t-1}。
`run_slice` 保留为 M1 兼容路径；本模块提供 `run_meso`。
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, replace
import numpy as np

from socsim.accounting import Check, InvariantViolation, rel_residual
from socsim.cells import Grid, calibrate
from socsim.mechanisms.cost import solve_labor_demand, solve_long_run
from socsim.mechanisms.production import SwitchState, evaluate_meso
from socsim.meso_policy import build_policy_paths
from socsim.pack import annual_to_quarter_rate, validate_pack, validate_scenario
from socsim.runner import RunResult, config_hash, resolved_config
from socsim.schema import Pack, Scenario


@dataclass
class MesoState:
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
    LFPR: float
    LF: float
    U: float
    NLF: float
    U_o: np.ndarray
    T_stock: float
    T_band: np.ndarray
    w_bar_prev: float
    u_tot_prev: float
    u_o_prev: np.ndarray
    Kc_hist: list
    Ka_hist: list
    tau_c_prev: np.ndarray
    sep_backlog: np.ndarray


def _les_demand(Ydisp_prev: np.ndarray, p_prev: np.ndarray, tau_c_prev: np.ndarray,
                gamma: np.ndarray, beta: np.ndarray, s_d: np.ndarray) -> np.ndarray:
    """分位 LES 消费 + 预算/非负投影（active-set），返回 (10, ni)。"""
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
            vals = gamma[idx] + beta[idx] * (budget - float(np.dot(p_c[idx], gamma[idx]))) / p_c[idx]
            neg = vals < 0.0
            if not np.any(neg):
                C[d, idx] = vals
                break
            active[idx[neg]] = False
    return C


def _waterfill(total: float, capacity: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """按权重分配 total，满足 0<=H<=capacity；capacity 用尽后按剩余权重再分配。"""
    shape = np.shape(capacity)
    cap = np.asarray(capacity, float).ravel()
    w = np.where(cap > 0, np.maximum(np.asarray(weights, float).ravel(), 0.0), 0.0)
    H = np.zeros_like(cap)
    if total <= 0.0:
        return H.reshape(shape)
    free = np.ones_like(cap, dtype=bool)
    remaining = min(float(total), float(cap.sum()))
    for _ in range(cap.size + 2):
        if remaining <= 1e-14:
            break
        idx = np.where(free & (cap > H + 1e-15))[0]
        if len(idx) == 0:
            break
        ws = w[idx].sum()
        if ws <= 1e-15:
            idx = idx[cap[idx] > H[idx] + 1e-15]
            if len(idx) == 0:
                break
            share = np.full(len(idx), remaining / len(idx))
        else:
            share = remaining * w[idx] / ws
        room = cap[idx] - H[idx]
        hit = share >= room - 1e-15
        if np.any(hit):
            add = np.where(hit, room, share)
            H[idx] += add
            remaining -= float(add.sum())
            free[idx[hit]] = False
        else:
            H[idx] += share
            remaining = 0.0
    return H.reshape(shape)


def _initial_state(pack: Pack, scenario: Scenario):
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
    pol = build_policy_paths(pack, scenario)

    # 基期 r_A0 / KA0（q_A 路径若下降则重算 KA0，保持基期 KKT）
    KA0 = base.V_A / float(pol["rA"][0])
    base = replace(base, KA0=KA0)
    g_i = np.asarray(d.industry_growth, float)

    # 初始人口/劳动
    pop_g_q = annual_to_quarter_rate(p["g_pop_annual"])
    pop_path = d.demography.pop_0 * (1.0 + pop_g_q) ** np.arange(T + 1)
    Pop0 = float(pop_path[0])
    E0 = float(grid.L0.sum())
    # 初始 u_o(0)=u_ref（spec §8.4）：U_o0 按职业就业比例分配，再由 E+U 定 LFPR/LF
    ratio_u = float(p["u_ref"]) / max(1.0 - float(p["u_ref"]), 1e-12)
    U_o0 = ratio_u * grid.L0.sum(axis=0)
    U0 = float(U_o0.sum())
    LF0 = E0 + U0
    LFPR0 = min(0.99, LF0 / max(Pop0, 1e-12))
    LF0 = LFPR0 * Pop0
    NLF0 = max(0.0, Pop0 - LF0)
    L_full0 = grid.L0 + U_o0[None, :] * grid.L0 / np.maximum(grid.L0.sum(axis=0)[None, :], 1e-12)
    ev_cap0 = evaluate_meso(grid, base, p, L_full0, base.KC0, base.KA0, base.theta0,
                            np.full(ni, base.ad0), base.alpha, t=0, phi=1.0, x=grid.x,
                            g_i=np.zeros(ni), sw=SwitchState())
    Ycap0 = ev_cap0["Y_act"]; Ycap0_sum = float(Ycap0.sum())
    Y0 = base.Y0
    nx_ratio = np.asarray(d.demand.NX_share, float); NX0 = nx_ratio * Y0
    NX_total = float(NX0.sum()); share_NX = NX0 / NX_total if abs(NX_total) > 1e-12 else np.zeros(ni)
    G_share = np.asarray(d.demand.G_share, float)
    g_coeff = float(p["g_share"]) * float(Y0.sum()) / max(Ycap0_sum, 1e-12)
    nx_coeff = float(p["nx_share"]) * float(Y0.sum()) / max(Ycap0_sum, 1e-12)
    G0 = g_coeff * G_share * Ycap0_sum
    Dinv0 = p["delta_C"] * base.KC0 + p["delta_A"] * base.KA0
    C0 = Y0 - G0 - NX0 - Dinv0
    if np.any(C0 <= 0):
        raise ValueError("M2 基期消费残差 C0 必须全为正")

    B0 = float(p["B0_over_Y"]) * float(Y0.sum())
    w_bar0 = float((grid.w0 * grid.L0).sum() / max(E0, 1e-12))
    u_tot0 = U0 / max(LF0, 1e-12)
    u_o0 = U_o0 / np.maximum(grid.L0.sum(axis=0) + U_o0, 1e-12)
    W0_i = (grid.w0 * grid.L0).sum(axis=1); W_total0 = float(W0_i.sum())
    GOS0_i = Y0 - W0_i
    DEP0_i = p["delta_C"] * base.KC0 + p["delta_A"] * base.KA0
    NOS0 = float((GOS0_i - DEP0_i).sum())
    dec = d.deciles
    sigma_W = np.asarray(dec.sigma_W); sigma_adult = np.asarray(dec.sigma_adult)
    sigma_pen = np.asarray(dec.sigma_pen); sigma_ub = np.asarray(dec.sigma_ub)
    omega_K = np.asarray(dec.omega_K); omega_B = np.asarray(dec.omega_B)
    g_s = np.asarray(dec.g_s); s_d = np.clip(p["s_bar"] * g_s, 0.0, 0.999)
    t_w = np.asarray(d.tax.t_w, float)
    gamma = np.asarray(d.consumption.gamma, float); beta = np.asarray(d.consumption.beta, float)
    tau_c0 = np.asarray(d.tax.tau_c if d.tax.tau_c is not None else np.zeros(ni), float)
    Tr_pen0 = p["pen_t"] * p["elig_share"] * Pop0
    Tr_ub0 = p["cov_ub_0"] * p["rep_0"] * w_bar0 * U0

    G0_sum = float(G0.sum())
    Tr_total0 = Tr_pen0 + Tr_ub0

    C0_sum = float(C0.sum())
    ret_eff = float(p["ret"])

    def _ledger_raw(tax_scale: float):
        tw = np.clip(t_w * tax_scale, 0.0, 1.0)
        W_d = sigma_W * W_total0
        div_d = omega_K * (1.0 - ret_eff) * NOS0
        interest_d = omega_B * p["r"] * B0
        Tr_d = sigma_pen * Tr_pen0 + sigma_ub * Tr_ub0
        T_direct_d = tw * (W_d + Tr_d + div_d + interest_d)
        Ydisp = W_d + Tr_d + div_d + interest_d - T_direct_d
        Def0 = G0_sum + Tr_total0 + p["r"] * B0 - float(T_direct_d.sum())
        return Ydisp, Def0

    def _solve_ts_for_def() -> float:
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

    # 双标定：直接税标化倍率使基期 Def0=0；有效储蓄率 s_bar_eff（允许为负=给定财富下的负储蓄）
    # 使基期 LES 消费=C0。两者只属于 M2 基期闭合，不改变 pack 的原始锚点记录。
    tax_scale = _solve_ts_for_def()
    Ydisp_raw, _ = _ledger_raw(tax_scale)

    def _cons_total(sbar: float) -> float:
        sd = np.clip(sbar * g_s, -0.999, 0.999)
        return float(_les_demand(Ydisp_raw, np.ones(ni), np.zeros(ni), gamma, beta, sd).sum())

    # 消费随 s_bar 单调递减：c(-1)=高消费，c(0.95)=低消费
    c_at_low_sbar, c_at_high_sbar = _cons_total(-1.0), _cons_total(0.95)
    if c_at_high_sbar <= C0_sum <= c_at_low_sbar:
        lo, hi = -1.0, 0.95
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _cons_total(mid) > C0_sum:
                lo = mid
            else:
                hi = mid
        s_bar_eff = 0.5 * (lo + hi)
    else:
        s_bar_eff = 0.95 if c_at_high_sbar > C0_sum else -1.0
        # 极端兜底：仍不匹配则按比例缩放初始 Ydisp
        factor = C0_sum / max(_cons_total(s_bar_eff), 1e-12)
        Ydisp_raw = Ydisp_raw * factor
    s_d = np.clip(s_bar_eff * g_s, -0.999, 0.999)
    Ydisp_prev = Ydisp_raw
    C_d_prev = _les_demand(Ydisp_prev, np.ones(ni), np.zeros(ni), gamma, beta, s_d)
    t_w_base = np.clip(t_w * tax_scale, 0.0, 1.0)

    state = MesoState(
        L=grid.L0.copy(), w=grid.w0.copy(), KC=base.KC0.copy(), KA=base.KA0.copy(),
        p=np.ones(ni), ad_prev=np.full(ni, base.ad0), alpha=base.alpha.copy(),
        B=B0, Ydisp_prev=Ydisp_prev.copy(), Pop=Pop0, LFPR=LFPR0, LF=LF0, U=U0,
        NLF=NLF0, U_o=U_o0.copy(), T_stock=0.0, T_band=np.zeros(len(d.demography.nlf_band)),
        w_bar_prev=w_bar0, u_tot_prev=u_tot0, u_o_prev=u_o0.copy(),
        Kc_hist=[base.KC0.copy() for _ in range(4)],
        Ka_hist=[base.KA0.copy() for _ in range(4)],
        tau_c_prev=tau_c0.copy(), sep_backlog=np.zeros_like(grid.L0),
    )
    ctx = dict(grid=grid, base=base, p=p, d=d, ni=ni, no=no, T=T, start=scenario.horizon.start_year,
               pol=pol, g_i=g_i, pop_path=pop_path, Ycap0=Ycap0, Ycap0_sum=Ycap0_sum,
               Y0=Y0, nx_ratio=nx_ratio, share_NX=share_NX, G_share=G_share,
               g_coeff=g_coeff, nx_coeff=nx_coeff, G0=G0, NX0=NX0, C0=C0,
               sigma_W=sigma_W, sigma_adult=sigma_adult, sigma_pen=sigma_pen,
               sigma_ub=sigma_ub, omega_K=omega_K, omega_B=omega_B, s_d=s_d,
               gamma=gamma, beta=beta, tau_c0=tau_c0, t_w_base=t_w_base,
               w_bar0=w_bar0, tax_scale=tax_scale, lfpr_base=LFPR0, ret_eff=ret_eff)
    return state, ctx


def _vec_rel(a, b) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    denom = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
    return float(np.max(np.abs(a - b) / denom))


def _meso_checks(q: dict) -> list[Check]:
    checks = []
    E, U, NLF, Pop, LF, LFPR = (q[k] for k in ("E", "U", "NLF", "Pop", "LF", "LFPR"))
    r1 = max(rel_residual(E + U + NLF, Pop), rel_residual(LF, E + U),
             rel_residual(LF, LFPR * Pop), rel_residual(float(np.sum(q["U_o"])), U))
    checks.append(Check("I1", r1))
    # I2: 流量/存量一致（逐 cell 就业更新 + 总量 + 流量非负）
    r2 = max(
        _vec_rel(q["L_next"], q["L"] - q["S"] + q["H_hire"]),
        rel_residual(q["E_next"], E - float(q["S"].sum()) + float(q["H_hire"].sum())),
        rel_residual(q["LF_next"], q["LFPR_next"] * q["Pop_next"]),
        rel_residual(q["U_next"], q["LF_next"] - q["E_next"]),
        rel_residual(q["NLF_next"], q["Pop_next"] - q["LF_next"]),
        float(max(0.0, -np.min(q["S"]))), float(max(0.0, -np.min(q["H_hire"]))),
    )
    checks.append(Check("I2", r2))
    checks.append(Check("I3", float(np.max(np.abs(q["p"] * q["Y"] - (q["W"] + q["GOS"] + q["T_A"])) /
                                              np.maximum(1.0, np.abs(q["p"] * q["Y"]))))))
    Yv = float(np.dot(q["p"], q["Y"]))
    exp = float(np.dot(q["p"], q["Cr"] + q["Gr"] + q["NXr"] + q["I_dem_real"]))
    checks.append(Check("I4", rel_residual(Yv, exp)))
    checks.append(Check("I5", float(np.max(np.abs(q["Ydisp"] - (q["C_m"] + q["S_h"])) /
                                              np.maximum(1.0, np.abs(q["Ydisp"]))))))
    checks.append(Check("I6", rel_residual(q["B_next"], q["B_prev"] + q["Def"])))
    lhs = float(np.sum(q["S_h"])) + q["S_f_gross"] + q["S_gov"]
    rhs = float(np.dot(q["p"], q["I_dem_real"])) + float(q["NX_val"])
    checks.append(Check("I7", rel_residual(lhs, rhs)))
    r8 = max(_vec_rel(q["KC_next"], (1 - q["delta_C"]) * q["KC"] + q["I_C_real"]),
             _vec_rel(q["KA_next"], (1 - q["delta_A"]) * q["KA"] + q["I_A_real"]))
    checks.append(Check("I8", r8))
    r10 = max(
        float(np.max(np.abs(q["Y"] - np.minimum(q["Yd"], q["Yact"])) / np.maximum(1.0, np.abs(q["Y"])))),
        float(np.max(np.abs(q["ED"] - np.maximum(0.0, q["Yd"] - q["Yact"])) / np.maximum(1.0, np.abs(q["ED"]) + 1.0))),
        float(np.max(np.abs(q["Y"] - (q["Cr"] + q["Gr"] + q["NXr"] + q["I_dem_real"])) /
                         np.maximum(1.0, np.abs(q["Y"])))),
    )
    checks.append(Check("I10", r10))
    b = max(
        float(np.max(np.maximum(0.0, -q["Y"]))), float(np.max(np.maximum(0.0, q["u"] - 1.0))),
        float(np.max(np.maximum(0.0, -q["u"]))), float(np.max(np.maximum(0.0, q["xi"] - 1.0))),
        float(np.max(np.maximum(0.0, -q["xi"]))), float(np.max(np.maximum(0.0, -q["L"]))),
        float(np.max(np.maximum(0.0, -q["p"]))), float(max(0.0, q["T_stock"] - q["NLF"])),
        float(max(0.0, float(np.max(q["T_band"] - np.asarray(q["NLF_band"]) * q["NLF"])))),
        float(max(0.0, float(np.max(q["ad"] - 1.0)))), float(max(0.0, float(np.max(q["alpha"] - 1.0)))),
    )
    checks.append(Check("I12", b))
    checks.append(Check("I13", max(rel_residual(q["H"], 13.0 * q["h_base"] * q["phi"] * q["E"]),
                                   rel_residual(q["W_val"], q["W_val_check"]))))
    r14 = max(rel_residual(q["CPI"], 1.0), rel_residual(float(np.sum(q["T_d"])), q["T_direct"]),
              rel_residual(float(np.sum(q["Tr_d"])), q["Tr_total"]),
              float(max(0.0, q["T_stock"] - q["NLF"])))
    checks.append(Check("I14", r14))
    return checks


def _quarter_eval(state: MesoState, ctx: dict, t: int, controls: dict,
                  ablation: frozenset[str],
                  baseline_ydisp: np.ndarray | None = None,
                  record_extra: dict | None = None) -> tuple[MesoState, dict, list[Check], dict]:
    """单季八步求值（纯函数：不修改 state），返回 (next_state, rec, checks, diag)。"""
    grid, base, p, d = ctx["grid"], ctx["base"], ctx["p"], ctx["d"]
    pol = ctx["pol"]; ni, no = ctx["ni"], ctx["no"]
    grid_L = grid.L0
    theta_t = float(pol["theta"][t]); qA_t = float(pol["qA"][t]); rA_t = float(pol["rA"][t])
    phi_t = float(pol["phi"][t]); tau_A_t = float(pol["tau_A"][t])
    ubi_t = float(pol["ubi"][t]); w_min_t = float(pol["w_min"][t])
    cov_ub_t = float(pol["cov_ub"][t]); rep_ub_t = float(pol["rep_ub"][t])
    x_t = pol["x"][t]
    nu_t = np.zeros(ni) if "new_tasks" in ablation else pol["nu"][t]
    kappa_t = np.zeros(ni) if "complementarity" in ablation else pol["kappa"][t]
    sw = SwitchState(substitution=("substitution" not in ablation),
                     complementarity=("complementarity" not in ablation))
    tau_c_t = np.clip(ctx["tau_c0"] + float(pol["cons_tax_add"][t]) + float(controls["cons_add"]),
                      -0.9, 5.0)
    t_w_eff = np.clip(ctx["t_w_base"] * float(pol["income_tax_mult"][t]) * float(controls["tax_mult"]),
                      0.0, 1.0)
    share_equal = float(pol["share_equal"][t])
    earmark = pol["earmark"][t]

    # ---- Step 1/2: 产能与需求
    L_full = state.L + state.U_o[None, :] * state.L / np.maximum(state.L.sum(axis=0)[None, :], 1e-12)
    ev_cap = evaluate_meso(grid, base, p, L_full, state.KC, state.KA, theta_t, state.ad_prev,
                           state.alpha, t=t, phi=phi_t, x=x_t, g_i=ctx["g_i"], kappa=kappa_t, sw=sw)
    Ycap = ev_cap["Y_act"]; Ycap_val = float(np.dot(state.p, Ycap))
    gov_eff = float(pol["gov_eff"][t]); gov_plan = float(pol["gov_plan"][t])
    conv = float(ctx["Y0"].sum()) / max(ctx["Ycap0_sum"], 1e-12)
    g_cut = 1.0 - (1.0 - float(controls["cut"])) * float(p["g_nonrigid_share"])
    G_coeff = (ctx["g_coeff"] + gov_eff * conv) * g_cut
    G_plan = (ctx["g_coeff"] + gov_plan * conv) * ctx["G_share"] * Ycap_val / state.p
    G_req = G_coeff * ctx["G_share"] * Ycap_val / state.p
    NX_req = (ctx["nx_coeff"] * Ycap_val) * ctx["share_NX"] / state.p
    yd_for_les = baseline_ydisp if (baseline_ydisp is not None and "consumption_feedback" in ablation) else state.Ydisp_prev
    C_d = _les_demand(yd_for_les, state.p, state.tau_c_prev, ctx["gamma"], ctx["beta"], ctx["s_d"])
    C_req = C_d.sum(axis=0)
    KbarC = np.mean(np.stack(state.Kc_hist[-4:], axis=0), axis=0)
    KbarA = np.mean(np.stack(state.Ka_hist[-4:], axis=0), axis=0)
    I_C = np.maximum(0.0, p["delta_C"] * state.KC + p["lambda_C"] * (KbarC - state.KC))
    I_A = np.maximum(0.0, p["delta_A"] * state.KA + p["lambda_A"] * (KbarA - state.KA))
    E_I = I_C + qA_t * I_A
    B_I = np.asarray(d.investment.B_I, float)
    D_inv = (B_I @ E_I) / state.p
    Yd = C_req + D_inv + G_req + NX_req

    # ---- Step 3: 生产/配给/规则 R
    ev = evaluate_meso(grid, base, p, state.L, state.KC, state.KA, theta_t, state.ad_prev,
                       state.alpha, t=t, phi=phi_t, x=x_t, g_i=ctx["g_i"], kappa=kappa_t, sw=sw)
    Yact = ev["Y_act"]
    Y = np.minimum(Yd, Yact)
    xi = np.where(Yd > 0, Y / np.where(Yd > 0, Yd, 1.0), 1.0)
    ED = np.maximum(0.0, Yd - Yact)
    u = np.where(Yact > 0, Y / np.where(Yact > 0, Yact, 1.0), 0.0)
    delta_u = np.maximum(0.0, Yd / np.maximum(Yact, 1e-12) - 1.0) if np.any(xi < 1.0 - 1e-12) else np.zeros(ni)
    colsum = B_I.sum(axis=0)
    e_i = np.where((colsum > 0) & (E_I > 0), (B_I @ xi) / np.where(colsum > 0, colsum, 1.0), 0.0)
    E_real = e_i * E_I
    I_C_real = np.where(E_I > 0, E_real * (I_C / np.where(E_I > 0, E_I, 1.0)), 0.0)
    I_A_real = np.where(E_I > 0, E_real * (I_A / np.where(E_I > 0, E_I, 1.0)), 0.0)
    I_dem_real = (B_I @ E_real) / state.p
    denom_r = C_req + G_req + NX_req
    r_prime = np.where(denom_r > 1e-12, (Y - I_dem_real) / np.where(denom_r > 1e-12, denom_r, 1.0), 1.0)
    if np.any(r_prime < 0):
        pos = I_dem_real > 0
        if np.any(pos):
            scale = float(np.min(Y[pos] / I_dem_real[pos]))
            if 0.0 <= scale < 1.0:
                E_real = E_real * scale
                I_C_real = np.where(E_I > 0, E_real * (I_C / np.where(E_I > 0, E_I, 1.0)), 0.0)
                I_A_real = np.where(E_I > 0, E_real * (I_A / np.where(E_I > 0, E_I, 1.0)), 0.0)
                I_dem_real = (B_I @ E_real) / state.p
                r_prime = np.where(denom_r > 1e-12, (Y - I_dem_real) / np.where(denom_r > 1e-12, denom_r, 1.0), 1.0)
    if np.any(r_prime < -1e-9):
        raise InvariantViolation([Check("I10", float(np.max(np.abs(r_prime))))], t)
    C_real = r_prime * C_req; G_real = r_prime * G_req; NX_real = r_prime * NX_req
    C_d_real = np.where(C_req[None, :] > 0,
                        C_d * (C_real / np.where(C_req > 0, C_req, 1.0))[None, :], 0.0)
    ad_t = ev["ad"]

    # ---- Step 4: 意愿劳动/资本需求
    Y_target = np.maximum(Yd, 0.0)
    n_starts = int(ctx.get("cost_starts", 1))
    # 当前劳动已满足目标（相对差 <1e-6）时跳过成本求解：中性基线快速路径
    if np.max(np.abs(Y_target - Yact) / np.maximum(1.0, np.abs(Y_target))) < 1e-6:
        L_des = state.L.copy()
    else:
        sol = solve_labor_demand(grid, base, p, state.KC, state.KA, theta_t, state.ad_prev,
                                 state.alpha, t, phi_t, x_t, ctx["g_i"], state.w, Y_target,
                                 L_init=state.L, n_starts=n_starts)
        L_des = sol.L
    # 数值噪声（相对 <1e-3）吸附到当前量，避免中性基线上的伪招聘/伪投资
    mask_pos = grid.mask & (state.L > 0)
    if np.any(mask_pos) and np.max(np.abs(L_des[mask_pos] - state.L[mask_pos]) /
                                   np.maximum(state.L[mask_pos], 1e-12)) < 1e-3:
        L_des = state.L.copy()
    if np.max(np.abs(Y_target - base.Y0) / np.maximum(1.0, np.abs(base.Y0))) < 1e-6:
        Kc_star, Ka_star = state.KC.copy(), state.KA.copy()
    else:
        long_sol = solve_long_run(grid, base, p, theta_t, state.ad_prev, state.alpha, t, phi_t,
                                  x_t, ctx["g_i"], state.w, Y_target, p["r"] + p["delta_C"],
                                  np.full(ni, rA_t), n_starts=n_starts)
        Kc_star, Ka_star = long_sol.KC, long_sol.KA
    if np.max(np.abs(Kc_star - state.KC) / np.maximum(state.KC, 1e-12)) < 1e-3:
        Kc_star = state.KC.copy()
    if np.max(np.abs(Ka_star - state.KA) / np.maximum(state.KA, 1e-12)) < 1e-3:
        Ka_star = state.KA.copy()
    Kc_hist = (list(state.Kc_hist) + [Kc_star])[-4:]
    Ka_hist = (list(state.Ka_hist) + [Ka_star])[-4:]
    V = np.maximum(0.0, L_des - state.L)
    S_star = np.maximum(0.0, state.L - L_des) + state.sep_backlog
    s_cap = np.ones_like(state.L) if "matching" in ablation else float(p["s_max"]) * state.L
    S = np.minimum(S_star, s_cap)
    sep_backlog_next = np.maximum(0.0, S_star - S)

    # ---- Step 5: 完整劳动市场（三源池/技能距离/再培训/I2）
    g_w = float(p["g_w"])
    w_bar_trend = ctx["w_bar0"] * (1.0 + g_w) ** max(t - 1, 0)
    if "participation" in ablation:
        lfpr_star = float(ctx["lfpr_base"])
    else:
        lfpr_star = float(ctx["lfpr_base"] * np.exp(
            float(p["eps_w"]) * np.log(max(state.w_bar_prev / max(w_bar_trend, 1e-12), 1e-12))
            + float(p["eps_u"]) * (state.u_tot_prev - float(p["u_ref"]))
            + float(p["eps_ubi"]) * (ubi_t / max(ctx["w_bar0"], 1e-12))))
        lfpr_star = float(np.clip(lfpr_star, 0.01, 0.99))
    LFPR_next = float(np.exp(np.log(max(state.LFPR, 1e-9)) + float(p["lambda_LF"]) *
                             (np.log(lfpr_star) - np.log(max(state.LFPR, 1e-9)))))
    Pop_next = float(ctx["pop_path"][t + 1]) if t + 1 < len(ctx["pop_path"]) else float(state.Pop)
    LF_next = LFPR_next * Pop_next

    # 再培训存量（T ⊂ NLF）
    retrain = pol["retrain"][t]
    nlf_band = np.asarray(d.demography.nlf_band, float)
    sigma_age = np.asarray(d.demography.sigma_I_age, float)
    if retrain is not None:
        exp_q = retrain["annual_gdp_share"] * float(ctx["Y0"].sum())
        T_stock_t = exp_q / max(float(p["cost_per_participant_quarter"]), 1e-12)
        T_stock_t = min(T_stock_t, max(state.NLF, 0.0))
        T_band_t = T_stock_t * sigma_age
        cap_band = nlf_band * state.NLF
        if np.any(T_band_t > cap_band + 1e-9):
            fac = float(np.min(cap_band / np.maximum(T_band_t, 1e-12)))
            T_stock_t *= max(0.0, fac); T_band_t = T_stock_t * sigma_age
    else:
        T_stock_t = 0.0; T_band_t = np.zeros_like(nlf_band)
    T_avail = max(state.NLF - T_stock_t, 0.0)
    E_tot = float(state.L.sum())
    occ_share = state.L.sum(axis=0) / max(E_tot, 1e-12)
    src_occ = state.U_o + float(p["kappa_s_E"]) * state.L.sum(axis=0) + float(p["kappa_s_I"]) * T_avail * occ_share
    Pool = float(src_occ.sum())
    V_tot = float(V.sum())
    if "matching" in ablation:
        m = min(V_tot, Pool)
    else:
        m = min(float(p["m_0"]) * (Pool ** float(p["alpha_m"])) * (V_tot ** (1.0 - float(p["alpha_m"]))),
                V_tot, Pool) if V_tot > 1e-12 and Pool > 1e-12 else 0.0
    # 只有来自 U / NLF 的雇佣才是净新增就业；在职搜索（κ^s_E·E）是 E→E 流动，
    # 不增加总就业（避免 E 超过劳动力/人口）。同时受 0.99*Pop_next 劳动力上限约束。
    e_on = float(p["kappa_s_E"]) * E_tot
    i_pool = max(Pool - state.U - e_on, 0.0)
    new_hire_pool = state.U + i_pool
    m_new = m * (new_hire_pool / Pool) if Pool > 1e-12 else 0.0
    S_tot = float(S.sum())
    max_new_hire = max(0.0, 0.99 * Pop_next - (E_tot - S_tot))
    m_new = min(m_new, max_new_hire)
    if m_new > 0 and V_tot > 0:
        if "matching" in ablation:
            dest_w = V.copy()
        else:
            dist = np.asarray(d.skill_distance, float)
            theta_m = max(float(p["theta_m"]), 1e-12)
            # 每个来源职业 o' 到目标职业 o 的权重 × 行业空缺（chi_i 默认 1）
            src_share = src_occ / max(Pool, 1e-12)
            occ_factor = np.empty(no)
            for o in range(no):
                occ_factor[o] = float(np.sum(src_share * np.exp(-dist[:, o] / theta_m)))
            dest_w = V * occ_factor[None, :]
        H_hire = _waterfill(m_new, V, dest_w)
    else:
        H_hire = np.zeros_like(state.L)
    L_next = np.maximum(state.L - S + H_hire, 0.0)
    E_next = float(L_next.sum())
    if LF_next < E_next:
        LFPR_next = min(0.99, E_next / max(Pop_next, 1e-12))
        LF_next = LFPR_next * Pop_next
    U_next = max(0.0, LF_next - E_next)
    NLF_next = max(0.0, Pop_next - LF_next)
    # U_o 按失业/离职份额分配
    u_share = state.U_o + S.sum(axis=0)
    U_o_next = U_next * (u_share / u_share.sum()) if u_share.sum() > 1e-12 else U_next * np.full(no, 1.0 / no)
    if T_stock_t > NLF_next:
        T_stock_t = NLF_next; T_band_t = T_stock_t * sigma_age

    # ---- Step 6: 工资与价格
    LF_o = state.L.sum(axis=0) + state.U_o
    u_o_now = np.where(LF_o > 0, state.U_o / np.where(LF_o > 0, LF_o, 1.0), 0.0)
    w_trend = state.w * (1.0 + g_w)
    omega_star = w_trend * np.maximum(1.0 - float(p["beta_u"]) * (state.u_o_prev[None, :] - float(p["u_ref"])), 0.1)
    omega_res = w_trend + float(p["b_ub"]) * (cov_ub_t * rep_ub_t - float(p["cov_ub_0"]) * float(p["rep_0"])) * state.w_bar_prev + float(p["b_ubi"]) * ubi_t
    w_star = float(p["chi"]) * omega_star + (1.0 - float(p["chi"])) * omega_res
    ratio = np.where(w_trend > 0, w_star / w_trend, 1.0)
    kappa_down = float(p["kappa_up"]) * float(p["kappa_w_ratio"])
    log_adj = np.where(ratio >= 1.0, float(p["kappa_up"]), kappa_down) * np.log(np.maximum(ratio, 1e-12))
    w_new = np.maximum(state.w * np.exp(g_w + log_adj), w_min_t)
    W_i = (w_new * phi_t * state.L).sum(axis=1)
    C_cost = W_i + (p["r"] + p["delta_C"]) * state.KC + rA_t * state.KA
    c_a = C_cost / np.where(Y > 0, Y, 1.0)
    c_n = C_cost / np.where(Yact > 0, Yact, 1.0)
    m_i = np.asarray(d.markup, float)
    p_raw = state.p * (1.0 + float(p["kappa_p"]) * ((1.0 + m_i) * c_n / state.p - 1.0)
                       + float(p["kappa_u"]) * delta_u)
    p_raw = np.maximum(p_raw, 1e-6)
    CPI_raw = float(np.sum(np.asarray(d.tax.omega_CPI, float) * (1.0 + tau_c_t) * p_raw))
    p_new = p_raw / max(CPI_raw, 1e-12)

    # ---- Step 7: 收入/财政/分位账本
    T_A_i = tau_A_t * qA_t * state.KA
    GOS = p_new * Y - W_i - T_A_i
    DEP = p["delta_C"] * state.KC + p["delta_A"] * qA_t * state.KA
    NOS = float((GOS - DEP).sum())
    Y_val = float(np.dot(p_new, Y)); G_val = float(np.dot(p_new, G_real)); NX_val = float(np.dot(p_new, NX_real))
    T_tc = float(np.sum(tau_c_t * p_new * C_real))
    T_A_val = float(T_A_i.sum())
    Tr_pen = float(p["pen_t"]) * float(p["elig_share"]) * state.Pop
    Tr_pen *= 1.0 - (1.0 - float(controls["cut"])) * float(p["pension_cuttable_share"])
    Tr_ub = cov_ub_t * rep_ub_t * state.w_bar_prev * state.U
    Tr_ubi = ubi_t * float(p["theta_adult"]) * state.Pop
    Tr_ret = float(p["cost_per_participant_quarter"]) * T_stock_t
    Tr_div = T_A_val if earmark == "dividend" else 0.0
    Tr_total = Tr_pen + Tr_ub + Tr_ubi + Tr_ret + Tr_div
    W_total = float(W_i.sum())
    W_d = ctx["sigma_W"] * W_total
    ret_eff = float(ctx["ret_eff"])
    div_d = (1.0 - share_equal) * ctx["omega_K"] * (1.0 - ret_eff) * NOS \
        + share_equal * ctx["sigma_adult"] * (1.0 - ret_eff) * NOS
    interest_d = ctx["omega_B"] * float(p["r"]) * state.B
    Tr_d = ctx["sigma_pen"] * Tr_pen + ctx["sigma_ub"] * Tr_ub \
        + ctx["sigma_adult"] * (Tr_ubi + Tr_ret + Tr_div)
    T_direct_d = t_w_eff * (W_d + Tr_d + div_d + interest_d)
    Ydisp = W_d + Tr_d + div_d + interest_d - T_direct_d
    C_m_d = np.sum((1.0 + tau_c_t)[None, :] * p_new[None, :] * C_d_real, axis=1)
    S_h = Ydisp - C_m_d
    T_direct = float(T_direct_d.sum())
    T_t = T_direct + T_tc + T_A_val
    Def = G_val + Tr_total + float(p["r"]) * state.B - T_t
    B_next = state.B + Def
    S_f_gross = ret_eff * NOS + float(DEP.sum())
    S_gov = T_t - G_val - Tr_total - float(p["r"]) * state.B
    W_bar = float((w_new * phi_t * state.L).sum() / max(state.L.sum(), 1e-12))
    H = 13.0 * float(p["h_base"]) * phi_t * E_tot
    W_val_check = float(np.sum(w_new * phi_t * state.L))

    # ---- Step 8: checks + next state
    q = dict(
        Pop=state.Pop, E=E_tot, U=state.U, NLF=state.NLF, LF=state.LF, LFPR=state.LFPR,
        U_o=state.U_o, L=state.L, L_next=L_next, S=S, H_hire=H_hire,
        E_next=E_next, U_next=U_next, NLF_next=NLF_next, Pop_next=Pop_next,
        LF_next=LF_next, LFPR_next=LFPR_next, T_stock=T_stock_t, T_band=T_band_t,
        NLF_band=nlf_band, Y=Y, Yact=Yact, Yd=Yd, u=u, xi=xi, ED=ED, ad=ad_t, alpha=state.alpha,
        p=p_new, W=W_i, GOS=GOS, T_A=T_A_i, Cr=C_real, Gr=G_real, NXr=NX_real,
        I_dem_real=I_dem_real, Ydisp=Ydisp, C_m=C_m_d, S_h=S_h,
        B_next=B_next, B_prev=state.B, Def=Def, S_f_gross=S_f_gross, S_gov=S_gov,
        KC_next=(1 - p["delta_C"]) * state.KC + I_C_real,
        KA_next=(1 - p["delta_A"]) * state.KA + I_A_real,
        KC=state.KC, KA=state.KA, I_C_real=I_C_real, I_A_real=I_A_real,
        delta_C=p["delta_C"], delta_A=p["delta_A"], NX_val=NX_val,
        H=H, h_base=float(p["h_base"]), phi=phi_t, W_val=W_total, W_val_check=W_val_check,
        CPI=float(np.sum(np.asarray(d.tax.omega_CPI) * (1.0 + tau_c_t) * p_new)),
        T_d=T_direct_d, T_direct=T_direct, Tr_d=Tr_d, Tr_total=Tr_total,
    )
    ch = _meso_checks(q)
    if any(not c.ok for c in ch):
        raise InvariantViolation(ch, t)
    next_state = MesoState(
        L=L_next, w=w_new, KC=q["KC_next"], KA=q["KA_next"], p=p_new, ad_prev=ad_t,
        alpha=np.clip(1.0 - (1.0 - state.alpha) * (1.0 + nu_t), 1e-6, 1.0 - 1e-6),
        B=B_next, Ydisp_prev=Ydisp, Pop=Pop_next, LFPR=LFPR_next, LF=LF_next,
        U=U_next, NLF=NLF_next, U_o=U_o_next, T_stock=T_stock_t, T_band=T_band_t,
        w_bar_prev=W_bar, u_tot_prev=(U_next / max(LF_next, 1e-12)), u_o_prev=u_o_now,
        Kc_hist=Kc_hist, Ka_hist=Ka_hist, tau_c_prev=tau_c_t, sep_backlog=sep_backlog_next,
    )
    rec = {
        "Y": Y, "Yact": Yact, "Yd": Yd, "u": u, "xi": xi, "ED": ED,
        "Cr": C_real, "Gr": G_real, "NXr": NX_real, "W": W_i, "GOS": GOS,
        "p": p_new, "ad": ad_t, "A": ev["A"], "H": np.array([H]),
        "G_plan": G_plan, "G_impl": G_req, "unemployment_rate": np.array([state.U / max(state.LF, 1e-12)]),
        "labor_share": np.array([W_total / max(Y_val, 1e-12)]),
        "deficit_to_gdp": np.array([Def / max(Y_val, 1e-12)]),
        "capital_share": np.array([float(GOS.sum()) / max(Y_val, 1e-12)]),
        "Ydisp": Ydisp, "T_stock": np.array([T_stock_t]), "w_bar": np.array([W_bar]),
        "L_ind": state.L.sum(axis=1), "H_ind": 13.0 * float(p["h_base"]) * phi_t * state.L.sum(axis=1),
    }
    diag = {"Y_val": Y_val, "Def": Def, "def_ratio": Def / max(Y_val, 1e-12),
            "B_next": B_next, "T_stock": T_stock_t}
    return next_state, rec, ch, diag


def _bisect_one(state, ctx, t, controls0, ablation, baseline_ydisp, mode, instrument,
                target_ratio, warnings):
    """求解单一融资工具使赤字率=target；返回 (controls, eval_result)。"""
    p = ctx["p"]; d = ctx["d"]

    def ctrl_with(val):
        c = dict(controls0)
        if mode == "tax" and instrument == "income_tax":
            c["tax_mult"] = val
        elif mode == "tax" and instrument == "consumption_tax":
            c["cons_add"] = val
        elif mode == "cut":
            c["cut"] = val
        return c

    def f(val):
        ns, rec, ch, diag = _quarter_eval(state, ctx, t, ctrl_with(val), ablation,
                                          baseline_ydisp=baseline_ydisp)
        return diag["def_ratio"], (ns, rec, ch, diag)

    if mode == "tax" and instrument == "income_tax":
        lo, hi = 0.0, min(3.0, 1.0 / max(float(np.max(ctx["t_w_base"])), 1e-6))
        lo = min(lo, hi)
    elif mode == "tax":
        lo, hi = 0.0, 1.0
    else:
        lo, hi = 0.0, 1.0
    # 递增/递减方向：税收↑/cut↑（cut↑=少削）→ Def↑；income_tax/cons_add↑→Def↓
    flo, res_lo = f(lo); fhi, res_hi = f(hi)
    increasing = fhi >= flo
    if abs(flo - target_ratio) < 1e-10:
        return ctrl_with(lo), res_lo
    if abs(fhi - target_ratio) < 1e-10:
        return ctrl_with(hi), res_hi
    if increasing:
        if target_ratio < flo:
            warnings.append(f"financing target unreachable at lower bound; clamp to {lo}")
            return ctrl_with(lo), res_lo
        if target_ratio > fhi:
            warnings.append(f"financing target unreachable at upper bound; clamp to {hi}")
            return ctrl_with(hi), res_hi
    else:
        if target_ratio > flo:
            warnings.append(f"financing target unreachable at lower bound; clamp to {lo}")
            return ctrl_with(lo), res_lo
        if target_ratio < fhi:
            warnings.append(f"financing target unreachable at upper bound; clamp to {hi}")
            return ctrl_with(hi), res_hi
    # 割线/区间混合：融资映射近似单调平滑，通常 4-8 次迭代足够
    x0, x1 = lo, hi
    g0, g1 = flo - target_ratio, fhi - target_ratio
    best = (abs(g0), lo, res_lo) if abs(g0) < abs(g1) else (abs(g1), hi, res_hi)
    for _ in range(14):
        if abs(g1 - g0) < 1e-15:
            xm = 0.5 * (x0 + x1)
        else:
            xm = x1 - g1 * (x1 - x0) / (g1 - g0)
        # 保持在内区间，避免割线跑出括号
        margin = 1e-4 * (hi - lo)
        xm = float(np.clip(xm, lo + margin, hi - margin))
        fm, res_m = f(xm)
        gm = fm - target_ratio
        if abs(gm) < 1e-8:
            return ctrl_with(xm), res_m
        if abs(gm) < best[0]:
            best = (abs(gm), xm, res_m)
        # 更新括号
        if (gm > 0) == (g1 > 0):
            x1, g1 = xm, gm
        else:
            x0, g0 = xm, gm
        if abs(hi - lo) < 1e-12:
            break
    return ctrl_with(best[1]), best[2]


def run_meso(pack: Pack, scenario: Scenario, ablation: str | list[str] | set[str] | None = None,
             *, _cost_starts: int = 1, _baseline_run: bool = False) -> RunResult:
    if pack.data.realism is not None:
        from socsim.realism import run_realistic
        return run_realistic(pack, scenario)
    if isinstance(ablation, str):
        ablation_set = frozenset({ablation})
    elif ablation is None:
        ablation_set = frozenset()
    else:
        ablation_set = frozenset(ablation)
    valid = {"substitution", "complementarity", "new_tasks", "consumption_feedback",
             "participation", "matching"}
    if not ablation_set.issubset(valid):
        raise ValueError(f"unknown ablation channel: {sorted(ablation_set - valid)}")
    validate_pack(pack)
    validate_scenario(scenario, pack, engine="meso")
    state, ctx = _initial_state(pack, scenario)
    ctx["cost_starts"] = _cost_starts
    pol = ctx["pol"]
    T = ctx["T"]
    # 融资目标：同季无卡基准赤字率（仅当存在非 deficit 融资卡时预跑）
    need_baseline = any(fin[0] != "deficit" for fin in pol["financing"]) or \
        ("consumption_feedback" in ablation_set)
    base_def = None
    base_ydisp = None
    if need_baseline and not _baseline_run:
        base_sc = scenario.model_copy(update={"cards": []})
        base_res = run_meso(pack, base_sc, ablation=None, _cost_starts=_cost_starts, _baseline_run=True)
        base_def = np.asarray(base_res.series["deficit_to_gdp"], float)[:, 0]
        base_ydisp = np.asarray(base_res.series["Ydisp"], float)
    rec: dict[str, list] = defaultdict(list)
    checks_all: list[tuple[int, list[Check]]] = []
    quarters: list[int] = []
    warnings: list[str] = []
    cur = state
    for t in range(T):
        quarters.append((ctx["start"] + t // 4) * 4 + (t % 4))
        mode, instrument = pol["financing"][t]
        controls = {"tax_mult": 1.0, "cons_add": 0.0, "cut": 1.0}
        by = base_ydisp[t] if (base_ydisp is not None and t < len(base_ydisp)) else None
        if mode == "deficit":
            ns, r_t, ch, diag = _quarter_eval(cur, ctx, t, controls, ablation_set, baseline_ydisp=by)
        else:
            target = float(base_def[t]) if base_def is not None else 0.0
            if mode == "tax" and instrument in ("income_tax", "consumption_tax"):
                controls, (ns, r_t, ch, diag) = _bisect_one(
                    cur, ctx, t, controls, ablation_set, by, "tax", instrument, target, warnings)
            elif mode == "cut":
                controls, (ns, r_t, ch, diag) = _bisect_one(
                    cur, ctx, t, controls, ablation_set, by, "cut", "cut", target, warnings)
            else:  # mixed: 交替用两种工具各承担一半缺口
                for _ in range(4):
                    # 先看当前赤字距离目标；让 income_tax 走一半，consumption_tax 收尾
                    ns0, r0, ch0, d0 = _quarter_eval(cur, ctx, t, controls, ablation_set, baseline_ydisp=by)
                    cur_def = d0["def_ratio"]
                    if abs(cur_def - target) < 1e-8:
                        break
                    mid_target = cur_def - 0.5 * (cur_def - target)
                    controls, (ns, r_t, ch, diag) = _bisect_one(
                        cur, ctx, t, controls, ablation_set, by, "tax", "income_tax", mid_target, warnings)
                    if abs(diag["def_ratio"] - target) < 1e-8:
                        break
                    controls, (ns, r_t, ch, diag) = _bisect_one(
                        cur, ctx, t, controls, ablation_set, by, "tax", "consumption_tax", target, warnings)
                    if abs(diag["def_ratio"] - target) < 1e-8:
                        break
        # 记录
        for k, val in r_t.items():
            if isinstance(val, np.ndarray) and val.ndim >= 2:
                rec[k].append(val.reshape(-1))
            elif isinstance(val, np.ndarray):
                rec[k].append(val)
            else:
                rec[k].append(np.array([val]))
        checks_all.append((t, ch))
        cur = ns
    cfg = resolved_config(pack, scenario, ",".join(sorted(ablation_set)) or None)
    meta = {"config_hash": config_hash(cfg), "resolved_config": cfg, "seed": scenario.seed,
            "ablation": ",".join(sorted(ablation_set)) or None, "n_quarters": T,
            "engine": "meso", "warnings": warnings}
    series = {k: np.stack(v) for k, v in rec.items()}
    from socsim.theory_v02 import compute_theory_accounts
    meta["theory_v02"] = compute_theory_accounts(pack, series)
    return RunResult(pack.meta.name, scenario.name, quarters, series, checks_all, meta)
