from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from socsim.cells import Grid, calibrate
from socsim.mechanisms.demand import slice_demand
from socsim.pack import load_pack, validate_scenario
from socsim.runner import run_slice
from socsim.schema import GovSpendingCard, Scenario


@pytest.fixture()
def ctx():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk)
    b = calibrate(pk, g)
    return pk, g, b, {k: v.value for k, v in pk.params.items()}


def _sc(pk, cards):
    return Scenario(name="impl-test", pack=pk.meta.name, seed=1,
                    horizon={"start_year": 2025, "years": 2}, cards=cards)


def _card(impl=None, delta=0.05, year=2025):
    kw = dict(type="policy.gov_spending", delta_gdp_share=delta, start_year=year)
    if impl is not None:
        kw["implementation"] = impl
    return GovSpendingCard(**kw)


def test_realization_scales_only_policy_delta(ctx):
    pk, g, b, p = ctx
    d0 = slice_demand(pk, b, p, [])
    full = slice_demand(pk, b, p, [_card()])
    half = slice_demand(pk, b, p, [_card({"realization_rate": 0.5, "lag_quarters": 0})])
    zero = slice_demand(pk, b, p, [_card({"realization_rate": 0.0, "lag_quarters": 0})])
    assert np.allclose(half.G - d0.G, 0.5 * (full.G - d0.G))
    assert np.allclose(zero.G, d0.G)
    assert np.allclose(full.G_plan, half.G_plan)
    assert np.allclose(full.G_plan, zero.G_plan)
    assert half.delta_g == pytest.approx(0.025)
    assert full.delta_g == pytest.approx(0.05)


def test_implementation_rate_changes_rationing_but_keeps_invariants(ctx):
    pk, *_ = ctx
    base = run_slice(pk, _sc(pk, []))
    full = run_slice(pk, _sc(pk, [_card()]))
    half = run_slice(pk, _sc(pk, [_card({"realization_rate": 0.5, "lag_quarters": 0})]))
    zero = run_slice(pk, _sc(pk, [_card({"realization_rate": 0.0, "lag_quarters": 0})]))
    for res in (full, half, zero):
        assert all(c.ok for _q, checks in res.checks for c in checks)
    ed_full = float(full.series["ED"][0].sum())
    ed_half = float(half.series["ED"][0].sum())
    assert ed_full > ed_half > 0.0
    assert float(full.series["G_impl"][0].sum()) > float(half.series["G_impl"][0].sum()) > float(base.series["G_impl"][0].sum())
    assert np.allclose(full.series["G_plan"], half.series["G_plan"])
    assert np.allclose(zero.series["ED"], 0.0)
    assert np.allclose(zero.series["Y"], base.series["Y"])
    assert np.allclose(zero.series["Gr"], base.series["Gr"])
    assert np.allclose(zero.series["Yd"], base.series["Yd"])


def test_default_implementation_matches_no_implementation(ctx):
    pk, *_ = ctx
    a = run_slice(pk, _sc(pk, [_card()]))
    b = run_slice(pk, _sc(pk, [_card({"realization_rate": 1.0, "lag_quarters": 0})]))
    for k in a.series:
        assert np.array_equal(a.series[k], b.series[k]), k


def test_lag_delays_card_activation_by_quarters(ctx):
    pk, *_ = ctx
    base = run_slice(pk, _sc(pk, []))
    lag = run_slice(pk, _sc(pk, [_card({"realization_rate": 1.0, "lag_quarters": 2})]))
    assert np.allclose(lag.series["ED"][:2], 0.0)
    assert np.allclose(lag.series["G_plan"][:2], base.series["G_plan"][:2])
    assert np.allclose(lag.series["G_impl"][:2], base.series["G_impl"][:2])
    assert float(lag.series["G_plan"][2].sum()) > float(base.series["G_plan"][2].sum())


def test_implementation_schema_ranges_and_horizon_warning(ctx):
    pk, *_ = ctx
    with pytest.raises(ValidationError):
        _card({"realization_rate": 1.1, "lag_quarters": 0})
    with pytest.raises(ValidationError):
        _card({"realization_rate": 1.0, "lag_quarters": 9})
    with pytest.raises(ValidationError):
        _card({"realization_rate": 1.0, "lag_quarters": -1})
    sc = Scenario(name="warn", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 1},
                  cards=[_card({"realization_rate": 1.0, "lag_quarters": 1}, year=2025)])
    warns = validate_scenario(sc, pk)
    assert not any("lag_quarters" in w for w in warns)
    sc2 = Scenario(name="warn2", pack=pk.meta.name, seed=1,
                   horizon={"start_year": 2025, "years": 1},
                   cards=[_card({"realization_rate": 1.0, "lag_quarters": 4})])
    assert any("lag_quarters" in w for w in validate_scenario(sc2, pk))
