from pathlib import Path

import numpy as np
import pytest

from socsim.pack import ScenarioValidationError, load_pack, validate_pack, validate_scenario
from socsim.realism import (_initial_state_realism, _peasant_absorption_cap,
                           _quarter_eval_realism, plausibility_gates, run_realistic)
from socsim.schema import Scenario, Horizon
from socsim.meso import run_meso

PACK = Path("packs/ussr_1922/pack.yaml")


def _scenario(years=2):
    pk = load_pack(PACK)
    return pk, Scenario(name="realism", pack=pk.meta.name, seed=42,
                        horizon={"start_year": 1922, "years": years}, cards=[])


def test_realism_initial_state_dual_accounting():
    pk, sc = _scenario()
    validate_pack(pk)
    st, ctx = _initial_state_realism(pk, sc)
    rb = pk.data.realism
    # 正式就业 + 小农家庭 = 6000 万；人口核算包含正式失业与非劳动力
    assert st.L.sum() + st.P == pytest.approx(6000.0, rel=1e-6)
    assert st.L.sum() + st.P + st.U + st.NLF == pytest.approx(8200.0, rel=1e-9)
    # 基期总产出 = 正式 + 小农；初始价格单位化、无 AI 替代
    assert ctx["Y_f0_sum"] + ctx["Yp0"] == pytest.approx(343.335, rel=1e-4)
    assert np.allclose(st.p, 1.0)
    assert np.allclose(ctx["base"].omega, 0.0)
    assert st.u_formal_prev == pytest.approx(0.05, abs=1e-9)
    # 生产函数在基期精确复现
    from socsim.mechanisms.production import SwitchState, evaluate_meso
    ev = evaluate_meso(ctx["grid"], ctx["base"], ctx["p"], st.L, st.KC, st.KA,
                       ctx["theta_path"][0], st.ad_prev, st.alpha, t=1,
                       phi=1.0, x=ctx["x_path"][0], g_i=ctx["logA_path"][0],
                       kappa=ctx["kappa_path"][0], sw=SwitchState())
    assert np.allclose(ev["Y_act"], ctx["Y0_f"], rtol=1e-9)


def test_realism_short_run_is_plausible_and_deterministic():
    pk, sc = _scenario(years=3)
    r1 = run_realistic(pk, sc)
    r2 = run_realistic(pk, sc)
    assert r1.meta["engine"] == "meso_realism"
    assert r1.meta["plausibility"]["all_pass"] is True
    assert len(r1.quarters) == 12
    assert all(c.ok for _q, ch in r1.checks for c in ch)
    for k in r1.series:
        assert np.array_equal(r1.series[k], r2.series[k]), k
    rows = []
    for i in range(len(r1.quarters)):
        rows.append({
            "year": 1922 + i // 4,
            "Y_total": float(r1.series["Y_total"][i, 0]),
            "unemployment_rate": float(r1.series["unemployment_rate"][i, 0]),
            "labor_share": float(r1.series["labor_share"][i, 0]),
            "deficit_to_gdp": float(r1.series["deficit_to_gdp"][i, 0]),
            "debt_to_gdp": float(r1.series.get("debt_to_gdp", r1.series["deficit_to_gdp"])[i, 0]),
            "household_debt_to_gdp": float(r1.series["household_debt_to_gdp"][i, 0]),
            "resource_ratio": float(r1.series["R_ratio"][i, 0]),
        })
    gates = plausibility_gates(rows)
    assert gates["all_pass"], gates
    assert np.all(r1.series["Y_total"] > 0)
    assert np.all(r1.series["unemployment_rate"] >= 0)
    assert np.all(r1.series["unemployment_rate"] <= 0.25)
    assert np.all((r1.series["labor_share"] > 0.45) & (r1.series["labor_share"] < 0.60))
    assert np.allclose(r1.series["p"], 1.0)
    # 二元劳动市场：小农不会低于最低保留份额
    assert np.all(r1.series["P"] >= pk.data.realism.min_peasant_labor_share *
                  pk.data.realism.peasant_labor_0 - 1e-6)


def test_realism_replay_dual_gdp_and_industry_shares():
    pk, sc = _scenario(years=2)
    from socsim.replay import load_observations, run_replay
    obs = load_observations(Path("packs/ussr_1922/history/1922_base.yaml"))
    res, rr = run_replay(pk, sc, obs, engine="meso")
    assert res.meta["engine"] == "meso_realism"
    cal = rr.summary["calibration"]
    assert cal["n_compared"] == 14
    # 基期锚点复现（不是外部验证）：二元总产出 + 并入农业的小农产出
    assert cal["mean_rel_error"] < 0.03


def test_realism_shock_layer_is_seeded_and_optional():
    pk, sc = _scenario(years=2)
    st, ctx = _initial_state_realism(pk, sc)
    # 默认 pack 是确定性核心（shock=0）
    assert np.allclose(ctx["tfp_shock_path"], 0.0)
    assert np.allclose(ctx["inv_shock_path"], 0.0)
    rb = pk.data.realism.model_copy(update={
        "tfp_shock_sigma_annual": 0.02, "investment_shock_sigma_annual": 0.04})
    pk2 = pk.model_copy(update={"data": pk.data.model_copy(update={"realism": rb})})
    r0 = run_realistic(pk, sc)
    r1 = run_realistic(pk2, sc)
    r2 = run_realistic(pk2, sc)
    assert all(c.ok for _q, ch in r1.checks for c in ch)
    for k in r1.series:
        assert np.array_equal(r1.series[k], r2.series[k]), k
    # 非零冲击确实改变轨迹（不是静默无效）
    assert not np.allclose(r1.series["Y_total"], r0.series["Y_total"], rtol=1e-9, atol=1e-9)
    assert np.all(r1.series["Y_total"] > 0)
    assert np.all((r1.series["labor_share"] > 0.45) & (r1.series["labor_share"] < 0.60))


def test_realism_optional_open_economy_and_income_demography():
    pk, sc = _scenario(years=2)
    rb = pk.data.realism.model_copy(update={
        "export_share_0": 0.02, "import_share_0": 0.015, "world_growth_annual": 0.02,
        "pop_growth_income_response": 0.8, "investment_profit_sensitivity": 0.5})
    pk2 = pk.model_copy(update={"data": pk.data.model_copy(update={"realism": rb})})
    res = run_realistic(pk2, sc)
    assert all(c.ok for _q, ch in res.checks for c in ch)
    assert res.meta["plausibility"]["all_pass"] is True
    assert np.all(np.isfinite(res.series["Y_total"])) and np.all(res.series["Y_total"] > 0)
    assert np.all(np.isfinite(np.asarray(res.series["NXr"], float)))


def test_realism_peasant_absorption_cap_has_no_late_compounding():
    pk, _ = _scenario()
    rb = pk.data.realism
    P0 = rb.peasant_labor_0
    P_min = rb.min_peasant_labor_share * P0
    # 早期允许至多 1.25×当前（且不超过 1.25×P0）
    assert _peasant_absorption_cap(P0, P0, P_min, rb) == pytest.approx(1.25 * P0)
    assert _peasant_absorption_cap(0.6 * P0, P0, P_min, rb) == pytest.approx(0.75 * P0)
    # 城市化完成后（低于残余阈值）不再允许净吸收，避免复利式再小农化
    residual = P_min + rb.peasant_absorption_buffer * P0
    assert _peasant_absorption_cap(P_min, P0, P_min, rb) == pytest.approx(P_min)
    assert _peasant_absorption_cap(residual - 1.0, P0, P_min, rb) == pytest.approx(residual - 1.0)


def test_realism_tax_cards_run_and_unsupported_cards_rejected():
    pk, _ = _scenario(years=1)
    for card in [
        {"type": "policy.consumption_tax", "delta_rate": 0.10, "start_year": 1922},
        {"type": "policy.income_tax", "multiplier": 1.1, "start_year": 1922},
        {"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 1922},
    ]:
        sc = Scenario(name="card", pack=pk.meta.name, seed=42,
                      horizon={"start_year": 1922, "years": 1}, cards=[card])
        validate_scenario(sc, pk, engine="meso")
        res = run_realistic(pk, sc)
        assert all(c.ok for _q, ch in res.checks for c in ch)
        # 家庭负储蓄不超过宣称的 20% 信贷上限（允许数值小误差）
        s_h = res.series["S_h_total"][0, 0]
        ydisp = res.series["Ydisp"][0].sum()
        assert s_h >= -(pk.data.realism.household_credit_limit + 0.01) * ydisp
    for bad in [
        {"type": "policy.financing", "mode": "tax", "instrument": "income_tax", "start_year": 1922},
        {"type": "policy.retraining", "annual_gdp_share": 0.01, "duration_quarters": 4,
         "distance_cut": 0.5, "match_gain": 0.5, "start_year": 1922},
        {"type": "tech.ai_progress", "capability_growth_annual": 0.1, "start_year": 1922},
        {"type": "tech.exposure", "delta": 0.2, "start_year": 1922},
        {"type": "tech.new_tasks", "annual_expansion": 0.1, "start_year": 1922},
        {"type": "tech.complementarity", "kappa": 2.0, "start_year": 1922},
        {"type": "policy.robot_tax", "rate": 0.1, "start_year": 1922},
    ]:
        sc = Scenario(name="bad", pack=pk.meta.name, seed=42,
                      horizon={"start_year": 1922, "years": 1}, cards=[bad])
        with pytest.raises(ScenarioValidationError):
            validate_scenario(sc, pk, engine="meso")


def test_run_meso_dispatches_realism_and_keeps_legacy_engines():
    pk, sc = _scenario(years=1)
    res = run_meso(pk, sc)
    assert res.meta["engine"] == "meso_realism"
    # 旧包（mini_slice）仍走 M2
    mini = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc2 = Scenario(name="mini", pack=mini.meta.name, seed=1,
                   horizon={"start_year": 2025, "years": 1}, cards=[])
    res2 = run_meso(mini, sc2)
    assert res2.meta.get("engine", "meso") == "meso"


def test_realism_wage_target_and_engel_structural_change():
    """M2.6 回归：劳动份额目标不再被基期份额稀释；Engel 需求使农业下降、服务上升。"""
    pk, sc = _scenario(years=12)
    res = run_realistic(pk, sc)
    assert res.meta["plausibility"]["all_pass"] is True
    assert all(c.ok for _q, ch in res.checks for c in ch)
    ls = res.series["labor_share"][:, 0]
    assert ls[-1] > 0.54  # 旧式均衡约 0.52（目标被稀释），修后 12 年约 0.57
    Yf = res.series["Y"][-1]
    Yp = float(res.series["Y_peasant"][-1, 0])
    tot = float(Yf.sum()) + Yp
    agri = float(Yf[0] + Yp) / tot
    services = float(Yf[5:].sum()) / tot
    assert agri < 0.39  # 旧版 12 年约 0.41，新版约 0.35
    assert services > 0.375  # 旧版约 0.35，新版约 0.40


def test_plausibility_gates_fail_on_empty_missing_or_nonfinite():
    good = [
        {"year": 1922, "Y_total": 100.0, "unemployment_rate": 0.05,
         "labor_share": 0.50, "deficit_to_gdp": 0.0, "debt_to_gdp": 0.2,
         "household_debt_to_gdp": 0.1, "resource_ratio": 0.9},
        {"year": 1923, "Y_total": 102.0, "unemployment_rate": 0.05,
         "labor_share": 0.50, "deficit_to_gdp": 0.0, "debt_to_gdp": 0.2,
         "household_debt_to_gdp": 0.1, "resource_ratio": 0.9},
    ]
    assert plausibility_gates(good)["all_pass"] is True
    # 空行 / 缺键 / NaN 都不能被当成“通过”
    assert plausibility_gates([])["all_pass"] is False
    assert plausibility_gates([{"year": 1922, "Y_total": 100.0}])["all_pass"] is False
    bad_nan = [dict(r) for r in good]
    bad_nan[0]["unemployment_rate"] = float("nan")
    assert plausibility_gates(bad_nan)["all_pass"] is False
    bad_missing = [dict(r) for r in good]
    del bad_missing[1]["labor_share"]
    assert plausibility_gates(bad_missing)["all_pass"] is False
    # 家庭债务门禁也不能被缺键 / NaN / Inf 绕过
    for key in ("household_debt_to_gdp",):
        missing_hd = [dict(r) for r in good]
        del missing_hd[0][key]
        assert plausibility_gates(missing_hd)["all_pass"] is False
        for bad in (float("nan"), float("inf")):
            bad_hd = [dict(r) for r in good]
            bad_hd[0][key] = bad
            assert plausibility_gates(bad_hd)["all_pass"] is False


def test_realism_household_debt_stock_closes_and_is_bounded():
    """M2.7：家庭负储蓄形成债务存量；利息/偿还/上限闭合；门禁覆盖家庭债务。"""
    pk, sc = _scenario(years=12)
    res = run_realistic(pk, sc)
    assert all(c.ok for _q, ch in res.checks for c in ch)
    assert res.meta["plausibility"]["all_pass"] is True
    hd = res.series["household_debt"][:, 0]
    ratio = res.series["household_debt_to_gdp"][:, 0]
    assert np.all(hd >= -1e-9) and float(hd.max()) > 0.0
    assert np.all(ratio >= 0.0) and float(ratio.max()) <= 1.5
    # 家庭债务上限：不超过 debt_limit_ratio×4×可支配收入（数值小误差）
    limit = float(pk.data.realism.household_debt_limit_ratio)
    ydisp = res.series["Ydisp"].sum(axis=1)
    assert np.all(hd <= limit * 4.0 * ydisp + 1e-4)
    # 初始债务非零时也可闭合
    rb = pk.data.realism.model_copy(update={"household_debt_0_to_gdp": 0.3})
    pk2 = pk.model_copy(update={"data": pk.data.model_copy(update={"realism": rb})})
    r2 = run_realistic(pk2, _scenario(years=2)[1])
    assert all(c.ok for _q, ch in r2.checks for c in ch)
    assert np.all(r2.series["household_debt"] >= -1e-9)


def test_realism_household_interest_not_double_counted():
    """P1 回归：上期利息须加回后再按新税率缩放，当前期只扣一次利息。"""
    from dataclasses import replace
    pk, sc = _scenario(years=2)
    rb = pk.data.realism.model_copy(update={"household_debt_0_to_gdp": 0.3})
    pk2 = pk.model_copy(update={"data": pk.data.model_copy(update={"realism": rb})})
    st, ctx = _initial_state_realism(pk2, sc)
    assert np.allclose(st.interest_h_d_prev, 0.0)
    st1, rec, ch, diag = _quarter_eval_realism(st, ctx, 0)
    expected = float(pk.params["r"].value) * st.household_debt * ctx["sigma_W"]
    assert np.allclose(st1.interest_h_d_prev, expected)
    assert all(c.ok for c in ch)
    # 第二期预算的上期利息加回项恰好等于上期已扣利息
    assert st1.interest_h_d_prev.sum() == pytest.approx(
        float(pk.params["r"].value) * st.household_debt)
    # 真正回归 Step 3 的加回逻辑：把 st1 的上期利息清零（等价于双重扣息），第二期
    # 消费预算应更低（Step 3 的加回项确实被使用），其余状态相同。
    st1_zero = replace(st1, interest_h_d_prev=np.zeros_like(st1.interest_h_d_prev))
    st2a, rec2a, ch2a, _ = _quarter_eval_realism(st1, ctx, 1)
    st2b, rec2b, ch2b, _ = _quarter_eval_realism(st1_zero, ctx, 1)
    assert all(c.ok for c in ch2a) and all(c.ok for c in ch2b)
    assert float(rec2a["C_m_total"][0]) > float(rec2b["C_m_total"][0]) + 1e-6


def test_pack_realism_labor_share_target_schema_bounds():
    """P3：labor_share_target 先验边界 [0.48, 0.65] 由 pydantic 强制（model_copy 不校验）。"""
    from pydantic import ValidationError
    pk, _ = _scenario()
    rb = pk.data.realism
    base = rb.model_dump()
    for bad in (0.479, 0.66):
        with pytest.raises(ValidationError):
            type(rb).model_validate({**base, "labor_share_target": bad})
    for good in (0.48, 0.65):
        assert type(rb).model_validate({**base, "labor_share_target": good}).labor_share_target == good
