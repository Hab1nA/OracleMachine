import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.runner import config_hash, resolved_config, run_slice


@pytest.fixture()
def pk():
    return load_pack(Path("packs/mini_slice/pack.yaml"))


def _sc(pk, cards=None, years=2):
    from socsim.schema import Scenario
    return Scenario(name="t", pack=pk.meta.name, seed=1,
                    horizon={"start_year": 2025, "years": years},
                    cards=cards or [])


def test_baseline_all_identities_and_t0_exact(pk):
    res = run_slice(pk, _sc(pk))
    assert len(res.quarters) == 8
    for q, checks in res.checks:
        assert all(c.ok for c in checks), (q, [(c.code, c.residual) for c in checks])
    Y = res.series["Y"]; Yact = res.series["Yact"]; Yd = res.series["Yd"]
    assert np.allclose(Yd[0], Yact[0], rtol=1e-12)     # 基线 t=0：需求=供给、u=1、ξ=1
    assert np.allclose(res.series["u"][0], 1.0)
    assert np.allclose(res.series["xi"][0], 1.0)
    # θ 增长 → 后面 Yact 严格大于 Y0；需求不变 → u<1、无 ED
    assert np.all(Yact[1:] > Yact[0] * (1 + 1e-9))
    assert np.allclose(Y[1:], Y[0], rtol=1e-12, atol=1e-12)
    assert np.all(res.series["ED"][1:] == 0)


def test_positive_card_triggers_rationing(pk):
    from socsim.schema import GovSpendingCard
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    res = run_slice(pk, _sc(pk, cards=[card]))
    for q, checks in res.checks:
        assert all(c.ok for c in checks)
    assert np.all(res.series["ED"][0] > 0)
    assert np.all(res.series["xi"][0] < 1.0)
    assert np.allclose(res.series["Y"][0], res.series["Yact"][0])
    assert np.all(res.series["Gr"][0] < res.series["G_plan"][0])   # 配给后实现政府购买 < 计划


def test_negative_card_reduces_output_without_rationing(pk):
    from socsim.schema import GovSpendingCard
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=-0.05, start_year=2025)
    res = run_slice(pk, _sc(pk, cards=[card]))
    assert np.all(res.series["ED"] == 0)
    assert np.all(res.series["Y"][0] < res.series["Yact"][0])
    assert np.all(res.series["u"][0] < 1.0)


def test_determinism_and_hash(pk):
    sc = _sc(pk)
    r1 = run_slice(pk, sc); r2 = run_slice(pk, sc)
    assert r1.meta["config_hash"] == r2.meta["config_hash"]
    for k in r1.series:
        assert np.array_equal(r1.series[k], r2.series[k])
    assert len(r1.meta["config_hash"]) == 64


def test_card_start_year_respected(pk):
    from socsim.schema import GovSpendingCard
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2026)
    res = run_slice(pk, _sc(pk, cards=[card]))
    assert np.allclose(res.series["ED"][:4], 0.0, atol=1e-12)     # 2025 四年（4 季）卡未生效
    assert np.all(res.series["ED"][4] > 0)       # 2026 起生效 → 配给


def test_resolved_config_hash_covers_pack_data(pk):
    sc = _sc(pk)
    cfg0 = resolved_config(pk, sc, None)
    assert cfg0["pack"]["data"]["employment"][0][0] == 2.0
    new_emp = [[2.5, *pk.data.employment[0][1:]], *pk.data.employment[1:]]
    new_data = pk.data.model_copy(update={"employment": new_emp})
    pk2 = pk.model_copy(update={"data": new_data})
    assert config_hash(resolved_config(pk2, sc, None)) != config_hash(cfg0)
