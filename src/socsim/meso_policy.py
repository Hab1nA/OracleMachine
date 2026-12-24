"""M2 政策卡解析：把 15 类场景卡解析为逐季生效参数路径（全实际量）。

同字段多卡：按出现顺序后者覆盖；卡 `implementation` 的 realization_rate/lag_quarters
对政策卡生效（tech 卡也支持 start_year/lag）。
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from socsim.pack import annual_to_quarter_rate
from socsim.schema import ALL_CARDS, Pack, Scenario

SLICE_CARDS = frozenset({"policy.gov_spending"})


def card_active(card, t: int, start_year: int) -> bool:
    lead = (int(card.start_year) - start_year) * 4
    impl = getattr(card, "implementation", None)
    if impl is not None:
        lead += int(impl.lag_quarters)
    return lead <= t


def _set_fields(card) -> set[str]:
    return set(getattr(card, "model_fields_set", set()))


def build_policy_paths(pack: Pack, scenario: Scenario) -> dict:
    p = {k: v.value for k, v in pack.params.items()}
    ni, no = len(pack.industries), len(pack.occupations)
    T = 4 * scenario.horizon.years
    start = scenario.horizon.start_year
    x0 = np.asarray(pack.data.exposure, float)
    cards = list(scenario.cards)

    def active(card, t):
        return card_active(card, t, start)

    def last_of(ctype: str, t):
        out = [c for c in cards if getattr(c, "type", None) == ctype and active(c, t)]
        return out[-1] if out else None

    # ---- 技术路径 theta / q_A / r_A
    theta = np.zeros(T + 1); qA = np.zeros(T + 1); theta[0] = p["theta0"]; qA[0] = p["q_A0"]
    base_theta_g = annual_to_quarter_rate(p["theta_growth_annual"])
    base_q_decay = max(0.0, 1.0 - p["q_A_decline_annual"]) ** 0.25
    for t in range(T):
        tg = base_theta_g
        qdec = base_q_decay
        # 同字段后者覆盖：按出现顺序更新显式给出的字段
        for c in cards:
            if getattr(c, "type", None) != "tech.ai_progress" or not active(c, t):
                continue
            fs = _set_fields(c)
            if "capability_growth_annual" in fs:
                tg = annual_to_quarter_rate(c.capability_growth_annual)
            if "cost_decline_annual" in fs:
                qdec = max(0.0, 1.0 - c.cost_decline_annual) ** 0.25
        theta[t + 1] = theta[t] * (1.0 + tg)
        qA[t + 1] = qA[t] * qdec
    qdot = qA[1:] - qA[:-1]
    tau_A = np.zeros(T)
    earmark = ["general"] * T
    for t in range(T):
        rc = last_of("policy.robot_tax", t)
        if rc is not None:
            tau_A[t] = float(rc.rate) / 4.0
            earmark[t] = rc.earmark
    rA = np.maximum((p["r"] + p["delta_A"] + tau_A) * qA[:T] - qdot,
                    0.2 * (p["r"] + p["delta_A"]) * qA[:T])

    # ---- 暴露度、新任务、互补系数
    x_path = np.zeros((T, ni, no)); nu_path = np.zeros((T, ni)); kappa_path = np.zeros((T, ni))
    for t in range(T):
        xt = x0.copy()
        for c in cards:
            if getattr(c, "type", None) != "tech.exposure" or not active(c, t):
                continue
            rows = range(ni) if c.industry is None else [pack.industries.index(c.industry)]
            cols = range(no) if c.occupation is None else [pack.occupations.index(c.occupation)]
            for i in rows:
                for o in cols:
                    if c.set is not None:
                        xt[i, o] = float(c.set)
                    else:
                        xt[i, o] = float(np.clip(xt[i, o] + float(c.delta), 0.02, 0.98))
        x_path[t] = xt
        nq = np.full(ni, float(p["nu"]))
        kp = np.full(ni, float(p["kappa_comp"]))
        for c in cards:
            if getattr(c, "type", None) != "tech.new_tasks" or not active(c, t):
                continue
            idx = range(ni) if not c.industries else [pack.industries.index(x) for x in c.industries]
            nq[list(idx)] = (1.0 + float(c.annual_expansion)) ** 0.25 - 1.0
        for c in cards:
            if getattr(c, "type", None) != "tech.complementarity" or not active(c, t):
                continue
            idx = range(ni) if not c.industries else [pack.industries.index(x) for x in c.industries]
            kp[list(idx)] = float(c.kappa)
        nu_path[t] = nq; kappa_path[t] = kp

    # ---- 劳动/政策路径
    phi = np.ones(T); ubi = np.zeros(T); w_min = np.full(T, float(p["w_min_0"]))
    cov_ub = np.full(T, float(p["cov_ub_0"])); rep_ub = np.full(T, float(p["rep_0"]))
    inc_mult = np.ones(T); cons_add = np.zeros(T); share_equal = np.zeros(T)
    retrain = [None] * T
    gov_eff = np.zeros(T); gov_plan = np.zeros(T)
    fin = [("deficit", "income_tax")] * T
    for t in range(T):
        year = start + t // 4
        # 工资/工时/UBI
        wc = last_of("policy.workweek_cap", t)
        if wc is not None:
            phi[t] = min(1.0, float(wc.max_weekly_hours) / max(float(p["h_base"]), 1e-12))
        uc = last_of("policy.ubi", t)
        if uc is not None:
            # amount_monthly_real 单位：元/月 → 万元/季 = ×3/10000
            amt_q = float(uc.amount_monthly_real) * 3.0 / 10000.0
            if uc.phase_in_years > 0:
                start_q = (int(uc.start_year) - start) * 4
                frac = min(1.0, max(0.0, (t - start_q + 1) / (uc.phase_in_years * 4.0)))
            else:
                frac = 1.0
            ubi[t] = amt_q * frac
        mc = last_of("policy.minimum_wage", t)
        if mc is not None:
            if mc.monthly_real is not None:
                w_min[t] = float(mc.monthly_real) * 3.0 / 10000.0
            else:
                years_el = max(0, year - int(mc.start_year))
                w_min[t] = float(p["w_min_0"]) * (1.0 + float(mc.annual_growth)) ** years_el
        ubc = last_of("policy.unemployment_benefit", t)
        if ubc is not None:
            cov_ub[t] = float(ubc.coverage); rep_ub[t] = float(ubc.replacement_rate)
        itc = last_of("policy.income_tax", t)
        if itc is not None:
            inc_mult[t] = float(itc.multiplier)
        ctc = last_of("policy.consumption_tax", t)
        if ctc is not None:
            cons_add[t] = float(ctc.delta_rate)
        crc = last_of("policy.capital_redistribution", t)
        if crc is not None:
            share_equal[t] = float(crc.share_equal)
        gsp = last_of("policy.gov_spending", t)
        if gsp is not None:
            impl = getattr(gsp, "implementation", None)
            rate = 1.0 if impl is None else float(impl.realization_rate)
            gov_plan[t] = float(gsp.delta_gdp_share)
            gov_eff[t] = float(gsp.delta_gdp_share) * rate
        rtc = last_of("policy.retraining", t)
        if rtc is not None:
            retrain[t] = dict(annual_gdp_share=float(rtc.annual_gdp_share),
                              duration_quarters=int(rtc.duration_quarters),
                              distance_cut=float(rtc.distance_cut),
                              match_gain=float(rtc.match_gain))
        fc = last_of("policy.financing", t)
        if fc is not None:
            fin[t] = (fc.mode, fc.instrument)

    return {
        "T": T, "start": start, "theta": theta, "qA": qA, "qdot": qdot,
        "rA": rA, "tau_A": tau_A, "earmark": earmark,
        "x": x_path, "nu": nu_path, "kappa": kappa_path,
        "phi": phi, "ubi": ubi, "w_min": w_min, "cov_ub": cov_ub, "rep_ub": rep_ub,
        "income_tax_mult": inc_mult, "cons_tax_add": cons_add,
        "share_equal": share_equal, "retrain": retrain,
        "gov_eff": gov_eff, "gov_plan": gov_plan, "financing": fin,
    }
