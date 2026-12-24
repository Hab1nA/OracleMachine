from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from socsim.cells import Grid, calibrate
from socsim.pack import load_pack, validate_pack
from socsim.schema import Pack


PACKS = [Path("packs/mini_slice/pack.yaml"), Path("packs/china_coarse/pack.yaml")]


@pytest.mark.parametrize("path", PACKS)
def test_m2_pack_validates_and_shapes(path):
    pk = load_pack(path)
    validate_pack(pk)
    assert pk.meta.schema_version == 2
    d = pk.data
    ni, no = len(pk.industries), len(pk.occupations)
    assert d.consumption is not None and d.investment is not None and d.tax is not None
    assert d.deciles is not None and d.demography is not None
    assert d.skill_distance is not None and d.markup is not None and d.industry_growth is not None
    assert len(d.consumption.beta) == ni and len(d.consumption.gamma) == ni
    assert np.asarray(d.investment.B_I).shape == (ni, ni)
    assert np.allclose(np.asarray(d.investment.B_I).sum(axis=0), 1.0, atol=1e-6)
    assert len(d.tax.t_w) == 10 and len(d.tax.omega_CPI) == ni
    assert len(d.markup) == ni and len(d.industry_growth) == ni
    assert np.asarray(d.skill_distance).shape == (no, no)
    assert np.allclose(d.skill_distance, np.asarray(d.skill_distance).T)
    assert np.allclose(np.diag(d.skill_distance), 0.0)
    assert sum(d.deciles.sigma_W) == pytest.approx(1.0, abs=1e-6)
    assert sum(d.deciles.omega_K) == pytest.approx(1.0, abs=1e-6)
    assert float(np.mean(d.deciles.g_s)) == pytest.approx(1.0, abs=1e-6)
    assert sum(d.demography.nlf_band) == pytest.approx(1.0, abs=1e-6)
    assert len(d.demography.nlf_band) == len(d.demography.sigma_I_age) == 6


@pytest.mark.parametrize("path", PACKS)
def test_m2_baseline_consumption_and_les_reproduce(path):
    pk = load_pack(path)
    g = Grid.from_pack(pk)
    b = calibrate(pk, g)
    p = {k: v.value for k, v in pk.params.items()}
    Y0, nx = b.Y0, np.asarray(pk.data.demand.NX_share, float)
    g_vec = np.asarray(pk.data.demand.G_share, float)
    G0 = p["g_share"] * g_vec * Y0.sum()
    Dinv0 = p["delta_C"] * b.KC0 + p["delta_A"] * p["q_A0"] * b.KA0
    C0 = Y0 - nx * Y0 - G0 - Dinv0
    assert np.all(C0 > 0)
    beta = np.asarray(pk.data.consumption.beta, float)
    gamma = np.asarray(pk.data.consumption.gamma, float)
    assert beta.sum() == pytest.approx(1.0, abs=1e-6)
    # LES 为每分位 γ_i：10 个分位合计 = 10γ + β(C0−10Σγ)
    repro = 10.0 * gamma + beta * (C0.sum() - 10.0 * gamma.sum())
    assert np.allclose(repro, C0, rtol=1e-4, atol=0.5)
    assert np.allclose(pk.data.tax.omega_CPI, beta, atol=1e-6)
    assert p["nx_share"] == pytest.approx(float((nx * Y0).sum() / Y0.sum()), rel=5e-4)


def test_v1_pack_without_m2_still_validates():
    raw = yaml.safe_load(Path("packs/mini_slice/pack.yaml").read_text(encoding="utf-8"))
    raw["meta"]["schema_version"] = 1
    for key in ("consumption", "investment", "tax", "deciles", "demography",
                "skill_distance", "markup", "industry_growth", "io", "ownership"):
        raw["data"].pop(key, None)
    from socsim.schema import FIXED_M2
    for k in FIXED_M2:
        raw["params"].pop(k, None)
    pk = Pack.model_validate(raw)
    validate_pack(pk)


def test_m2_pack_rejects_bad_blocks():
    raw = yaml.safe_load(Path("packs/mini_slice/pack.yaml").read_text(encoding="utf-8"))
    cases = []

    r = yaml.safe_load(yaml.safe_dump(raw))
    r["data"]["consumption"]["beta"][0] += 0.2
    cases.append(r)

    r = yaml.safe_load(yaml.safe_dump(raw))
    r["data"]["investment"]["B_I"][0][0] = 0.5
    cases.append(r)

    r = yaml.safe_load(yaml.safe_dump(raw))
    r["data"]["tax"]["t_w"][9] = 1.5
    cases.append(r)

    r = yaml.safe_load(yaml.safe_dump(raw))
    r["data"]["consumption"]["gamma"][0] = -1.0
    cases.append(r)

    r = yaml.safe_load(yaml.safe_dump(raw))
    r["data"]["demography"]["nlf_band"] = [0.5, 0.5]
    cases.append(r)
    for bad in cases:
        with pytest.raises(ValidationError):
            Pack.model_validate(bad)
