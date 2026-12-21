import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.cells import Grid, calibrate
from socsim.mechanisms.production import allocate_slice
from socsim.mechanisms.demand import slice_demand
from socsim.schema import GovSpendingCard


@pytest.fixture()
def ctx():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    return pk, g, b, {k: v.value for k, v in pk.params.items()}


def test_allocate_no_rationing_is_identity():
    Y_act = np.array([10.0, 20.0]); C = np.array([8.0, 15.0]); G = np.array([1.0, 2.0]); NX = np.array([1.0, 3.0])
    a = allocate_slice(Y_act, C, G, NX)
    assert np.allclose(a.xi, 1.0) and np.allclose(a.ED, 0.0)
    assert np.allclose(a.Y, a.Yd) and np.allclose(a.C_r, C)
    assert np.allclose(a.Y, a.C_r + a.G_r + a.NX_r)


def test_allocate_rationing_scales_components_proportionally():
    Y_act = np.array([7.0, 20.0]); C = np.array([8.0, 15.0]); G = np.array([1.0, 2.0]); NX = np.array([1.0, 3.0])
    a = allocate_slice(Y_act, C, G, NX)
    assert a.xi[0] == pytest.approx(7.0 / 10.0) and a.xi[1] == 1.0
    assert a.ED[0] == pytest.approx(3.0) and a.ED[1] == 0.0
    assert a.Y[0] == pytest.approx(7.0)
    assert a.C_r[0] == pytest.approx(8.0 * 0.7)
    assert a.C_r[0] + a.G_r[0] + a.NX_r[0] == pytest.approx(a.Y[0])
    assert np.all((a.u >= 0) & (a.u <= 1.0))


def test_demand_baseline_matches_y0(ctx):
    pk, g, b, p = ctx
    d = slice_demand(pk, b, p, active_cards=[])
    assert np.allclose(d.C + d.G + d.NX, b.Y0, rtol=1e-12)


def test_demand_positive_card_raises_demand(ctx):
    pk, g, b, p = ctx
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    d0 = slice_demand(pk, b, p, active_cards=[])
    d1 = slice_demand(pk, b, p, active_cards=[card])
    assert np.all(d1.G > d0.G)
    assert np.allclose((d1.C + d1.G + d1.NX) - (d0.C + d0.G + d0.NX),
                       0.05 * np.asarray(pk.data.demand.G_share) * b.Y0.sum())
