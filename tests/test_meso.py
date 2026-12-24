from pathlib import Path

import numpy as np
import pytest

from socsim.ablation import MESO_CHANNELS, run_ablation_meso, shapley_meso
from socsim.cli import main
from socsim.cells import Grid, calibrate
from socsim.mechanisms.cost import solve_labor_demand, solve_long_run
from socsim.mechanisms.production import SwitchState, evaluate_meso
from socsim.meso import run_meso
from socsim.pack import load_pack, load_scenario, validate_scenario
from socsim.replay import load_observations, run_replay
from socsim.report.build import build_report
from socsim.schema import Scenario


def _mini_scenario(years=1, cards=None):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    return pk, Scenario(name="meso", pack=pk.meta.name, seed=1,
                        horizon={"start_year": 2025, "years": years}, cards=cards or [])


def test_evaluate_meso_base_and_dynamic_terms():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    p = {k: v.value for k, v in pk.params.items()}
    ev = evaluate_meso(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"],
                       np.full(3, b.ad0), b.alpha.copy(), t=0, phi=1.0, x=g.x,
                       g_i=np.zeros(3), sw=SwitchState())
    assert np.allclose(ev["Y_act"], b.Y0, rtol=1e-12)
    assert np.allclose(ev["ad"], b.ad0, rtol=1e-10)
    assert np.allclose(ev["A"], 1.0)
    # 工时系数 φ 下降 → 产出下降
    ev2 = evaluate_meso(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"],
                        np.full(3, b.ad0), b.alpha.copy(), t=0, phi=0.8, x=g.x,
                        g_i=np.zeros(3), sw=SwitchState())
    assert np.all(ev2["Y_act"] < ev["Y_act"])


def test_cost_solver_base_multistart():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    p = {k: v.value for k, v in pk.params.items()}
    sol = solve_labor_demand(g, b, p, b.KC0.copy(), b.KA0.copy(), p["theta0"],
                             np.full(3, b.ad0), b.alpha.copy(), 0, 1.0, g.x,
                             np.asarray(pk.data.industry_growth, float), g.w0,
                             b.Y0.copy(), L_init=g.L0.copy(), n_starts=3)
    assert sol.success
    m = g.mask
    assert np.max(np.abs(np.log(sol.L[m] / g.L0[m]))) < 1e-4
    ev = evaluate_meso(g, b, p, sol.L, b.KC0, b.KA0, p["theta0"],
                       np.full(3, b.ad0), b.alpha.copy(), 0, 1.0, g.x,
                       np.asarray(pk.data.industry_growth, float))
    assert np.allclose(ev["Y_act"], b.Y0, rtol=1e-6)


def test_run_meso_mini_baseline_invariants_determinism(tmp_path):
    pk, sc = _mini_scenario(years=1)
    r1 = run_meso(pk, sc)
    assert len(r1.quarters) == 4
    for _q, checks in r1.checks:
        assert all(c.ok for c in checks), [(c.code, c.residual) for c in checks]
    for key in ("Y", "Yd", "Yact", "u", "xi", "ED", "Cr", "Gr", "NXr", "W", "GOS",
                "p", "H", "unemployment_rate", "labor_share", "deficit_to_gdp"):
        assert key in r1.series, key
    assert np.all(np.isfinite(r1.series["Y"]))
    assert np.all(r1.series["p"] > 0)
    assert np.all((r1.series["u"] >= -1e-12) & (r1.series["u"] <= 1 + 1e-12))
    assert np.all(r1.series["unemployment_rate"] >= 0)
    r2 = run_meso(pk, sc)
    assert r1.meta["config_hash"] == r2.meta["config_hash"]
    for k in r1.series:
        assert np.array_equal(r1.series[k], r2.series[k]), k
    out = build_report(r1, tmp_path / "meso")
    html = out.read_text(encoding="utf-8")
    assert "socsim" in html.lower() and "历史回放" not in html


def test_cli_run_meso_writes_artifacts(tmp_path):
    code = main(["run", "scenarios/examples/00_slice_baseline.yaml",
                 "-o", str(tmp_path / "m"), "--packs-dir", "packs", "--engine", "meso"])
    assert code == 0
    assert (tmp_path / "m" / "results_meso.parquet").exists()
    assert (tmp_path / "m" / "report.html").exists()


def test_long_run_solver_recovers_base():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    p = {k: v.value for k, v in pk.params.items()}
    rC = p["r"] + p["delta_C"]
    rA = np.full(3, (p["r"] + p["delta_A"]) * p["q_A0"])
    sol = solve_long_run(g, b, p, p["theta0"], np.full(3, b.ad0), b.alpha.copy(), 0, 1.0,
                         g.x, np.asarray(pk.data.industry_growth, float), g.w0, b.Y0.copy(),
                         rC, rA, n_starts=3)
    assert sol.success
    assert np.allclose(sol.KC / b.KC0, 1.0, rtol=1e-4, atol=1e-6)
    assert np.allclose(sol.KA / b.KA0, 1.0, rtol=1e-4, atol=1e-6)


CARD_CASES = [
    {"type": "tech.ai_progress", "capability_growth_annual": 0.1, "start_year": 2025},
    {"type": "tech.exposure", "set": 0.5, "start_year": 2025},
    {"type": "tech.new_tasks", "annual_expansion": 0.05, "start_year": 2025},
    {"type": "tech.complementarity", "kappa": 0.5, "start_year": 2025},
    {"type": "policy.ubi", "amount_monthly_real": 100.0, "start_year": 2025},
    {"type": "policy.robot_tax", "rate": 0.1, "earmark": "dividend", "start_year": 2025},
    {"type": "policy.retraining", "annual_gdp_share": 0.01, "duration_quarters": 4,
     "distance_cut": 0.5, "match_gain": 0.5, "start_year": 2025},
    {"type": "policy.workweek_cap", "max_weekly_hours": 35.0, "start_year": 2025},
    {"type": "policy.minimum_wage", "monthly_real": 2000.0, "start_year": 2025},
    {"type": "policy.income_tax", "multiplier": 1.1, "start_year": 2025},
    {"type": "policy.consumption_tax", "delta_rate": 0.05, "start_year": 2025},
    {"type": "policy.unemployment_benefit", "replacement_rate": 0.5, "coverage": 0.6,
     "start_year": 2025},
    {"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 2025},
    {"type": "policy.capital_redistribution", "share_equal": 0.2, "start_year": 2025},
]


@pytest.mark.parametrize("card", CARD_CASES)
def test_all_card_types_run_in_meso(card):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = Scenario(name="card", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 1}, cards=[card])
    validate_scenario(sc, pk, engine="meso")
    res = run_meso(pk, sc)
    assert all(c.ok for _q, ch in res.checks for c in ch)
    assert np.all(np.isfinite(res.series["Y"]))


def test_financing_modes_hit_no_card_target():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    base = run_meso(pk, Scenario(name="base", pack=pk.meta.name, seed=1,
                                 horizon={"start_year": 2025, "years": 1}, cards=[]))
    target = base.series["deficit_to_gdp"][:, 0]
    for mode, inst in (("tax", "income_tax"), ("tax", "consumption_tax"), ("tax", "mixed"),
                       ("cut", "income_tax")):
        sc = Scenario(name="fin", pack=pk.meta.name, seed=1,
                      horizon={"start_year": 2025, "years": 1},
                      cards=[{"type": "policy.gov_spending", "delta_gdp_share": 0.05,
                              "start_year": 2025},
                             {"type": "policy.financing", "mode": mode, "instrument": inst,
                              "start_year": 2025}])
        res = run_meso(pk, sc)
        assert all(c.ok for _q, ch in res.checks for c in ch)
        assert np.allclose(res.series["deficit_to_gdp"][:, 0], target, atol=2e-4), (mode, inst)


def test_meso_ablation_and_shapley_identity():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = Scenario(name="abl", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 1},
                  cards=[{"type": "policy.gov_spending", "delta_gdp_share": 0.05,
                          "start_year": 2025}])
    out = run_ablation_meso(pk, sc, channels=MESO_CHANNELS)
    for v in out.values():
        assert set(v["A_k"].keys()) == set(MESO_CHANNELS)
        assert v["I"] == pytest.approx(v["T"] - sum(v["A_k"].values()), abs=1e-12)
    sh = shapley_meso(pk, sc, channels=("substitution", "complementarity"))
    for m, val in sh["sum_phi"].items():
        assert val == pytest.approx(-sh["V"][m], abs=1e-12)


def test_meso_validation_engine_and_theory_v02(tmp_path):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = Scenario(name="v", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 1},
                  cards=[{"type": "policy.ubi", "amount_monthly_real": 100, "start_year": 2025}])
    validate_scenario(sc, pk, engine="meso")
    with pytest.raises(Exception):
        validate_scenario(sc, pk, engine="slice")
    yml = tmp_path / "ubi.yaml"
    yml.write_text("name: ubi\npack: mini_slice\nseed: 1\nhorizon: {start_year: 2025, years: 1}\n"
                   "cards:\n  - type: policy.ubi\n    amount_monthly_real: 100\n    start_year: 2025\n",
                   encoding="utf-8")
    assert main(["validate", str(yml), "--packs-dir", "packs", "--engine", "meso"]) == 0
    res = run_meso(pk, Scenario(name="th", pack=pk.meta.name, seed=1,
                                horizon={"start_year": 2025, "years": 1}, cards=[]))
    th = res.meta["theory_v02"]
    assert th["available"] and th["exploitation_rate"] is not None
    assert len(th["labor_values"]) == 3 and all(v >= 0 for v in th["labor_values"])
    assert sum(th["capital_income_by_ownership"].values()) == pytest.approx(
        max(float(res.series["GOS"][-1].sum()), 0.0), rel=1e-6)
    out = build_report(res, tmp_path / "rep")
    assert "理论 v0.2" in out.read_text(encoding="utf-8")


def test_meso_china_2024_replay_compares_unemployment():
    pk = load_pack(Path("packs/china_coarse/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/06_china_replay_2024.yaml"))
    obs = load_observations(Path("packs/china_coarse/history/2024_base.yaml"))
    res, rr = run_replay(pk, sc, obs, engine="meso")
    assert res.meta["engine"] == "meso"
    cal = rr.summary["calibration"]
    assert cal["n_compared"] == 14 and cal["mean_rel_error"] < 0.05
    hold = rr.summary["holdout"]
    assert hold["n_compared"] == 1  # 2024 失业率
    u2024 = [r for r in rr.rows if r["indicator"] == "unemployment_rate" and r["period"] == "2024"][0]
    assert u2024["status"] == "compared"
    assert abs(u2024["value_model"] - 5.1) < 1.0
    assert np.all(np.isfinite(res.series["Y"]))
