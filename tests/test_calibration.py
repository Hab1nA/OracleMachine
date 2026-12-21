import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.cells import Grid, calibrate


@pytest.fixture()
def pk():
    return load_pack(Path("packs/mini_slice/pack.yaml"))


def test_grid_shapes_and_mask(pk):
    g = Grid.from_pack(pk)
    assert g.L0.shape == (3, 6)
    assert g.x.shape == (3, 6)
    assert g.mask.dtype == bool
    assert not g.mask[0, 5] and g.mask[0, 0]


def test_weights_sum_to_one(pk):
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    assert np.allclose(b.s_E.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(b.s_N.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.isclose(b.s_E[0, 5], 0.0))          # 零就业单元权重 0（该单元 x>0, 但 L0=0）
    assert np.all((b.omega > 0) & (b.omega < 1))
    assert np.all((b.alpha > 0) & (b.alpha < 1))
    assert np.all((b.psi > 0) & (b.psi < 1))
    assert np.allclose(b.s_E[0], (g.w0 * g.L0 * g.x * g.mask)[0] / b.V_E[0])
    assert np.allclose(b.V_E[0], (g.w0 * g.L0 * g.x * g.mask)[0].sum())


def test_omega_equals_ai_share_0(pk):
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    assert np.allclose(b.omega, pk.params["ai_share_0"].value, rtol=1e-12)


def test_accounting_identities_of_base(pk):
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    # V_Z = V_E + V_A + V_N ; V_F = r_C*KC0 + V_Z ; Y0 = V_F
    assert np.allclose(b.V_Z, b.V_E + b.V_A + b.V_N)
    assert np.allclose(b.V_F, b.r_C * b.KC0 + b.V_Z)
    assert np.allclose(b.Y0, b.V_F)
