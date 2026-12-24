import time
from pathlib import Path

import numpy as np
import pytest

from socsim.meso import run_meso
from socsim.pack import load_pack
from socsim.schema import Scenario


def _neutral_pack():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    params = dict(pk.params)
    for name in ("g_w", "theta_growth_annual", "q_A_decline_annual"):
        params[name] = params[name].model_copy(update={"value": 0.0})
    pk = pk.model_copy(update={"params": params})
    pk = pk.model_copy(update={"data": pk.data.model_copy(
        update={"industry_growth": [0.0] * len(pk.industries)})})
    return pk


def test_neutral_baseline_stationary_60q():
    pk = _neutral_pack()
    sc = Scenario(name="neutral", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 15}, cards=[])
    t0 = time.perf_counter()
    res = run_meso(pk, sc)
    dt = time.perf_counter() - t0
    print(f"\n[perf] meso mini 60q: {dt * 1000:.1f} ms")
    assert dt < 10.0
    assert len(res.quarters) == 60
    for _q, checks in res.checks:
        assert all(c.ok for c in checks)
    Y = res.series["Y"].sum(axis=1)
    assert np.allclose(Y[-40:], Y[-40], rtol=1e-5, atol=1e-8)
    assert np.allclose(res.series["u"], 1.0, atol=1e-6)
    assert np.allclose(res.series["unemployment_rate"], 0.053, atol=1e-6)
    assert np.allclose(res.series["deficit_to_gdp"], 0.0, atol=1e-5)
    assert np.allclose(res.series["p"], 1.0, atol=1e-6)


@pytest.mark.parametrize("cards", [
    [{"type": "tech.ai_progress", "cost_decline_annual": 0.1, "start_year": 2025}],
    [{"type": "policy.gov_spending", "delta_gdp_share": -0.02, "start_year": 2025}],
    [{"type": "policy.income_tax", "multiplier": 1.1, "start_year": 2025}],
])
def test_meso_permanent_shocks_bounded(cards):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = Scenario(name="shock", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 2}, cards=cards)
    res = run_meso(pk, sc)
    for _q, checks in res.checks:
        assert all(c.ok for c in checks)
    assert np.all(np.isfinite(res.series["Y"])) and np.all(res.series["Y"] > 0)
    assert np.all((res.series["u"] >= -1e-9) & (res.series["u"] <= 1 + 1e-9))
    assert np.all(res.series["p"] > 0)
    # 有界：相对无冲击基准不超过 50%（不是回归原均衡的断言）
    base = run_meso(pk, Scenario(name="b", pack=pk.meta.name, seed=1,
                                 horizon={"start_year": 2025, "years": 2}, cards=[]))
    ratio = res.series["Y"].sum(axis=1) / base.series["Y"].sum(axis=1)
    assert np.all(np.abs(ratio - 1.0) < 0.5)
