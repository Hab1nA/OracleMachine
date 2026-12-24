from pathlib import Path

import numpy as np
import pytest

from socsim.cli import main
from socsim.cells import Grid, calibrate
from socsim.mechanisms.cost import solve_labor_demand
from socsim.mechanisms.production import SwitchState, evaluate_meso
from socsim.meso import run_meso
from socsim.pack import load_pack, load_scenario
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
