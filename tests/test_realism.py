from pathlib import Path

import numpy as np
import pytest

from socsim.pack import load_pack, validate_pack
from socsim.realism import (_initial_state_realism, _quarter_eval_realism,
                           plausibility_gates, run_realistic)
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
