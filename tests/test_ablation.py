import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.runner import run_slice
from socsim.ablation import run_ablation, slice_metrics
from socsim.schema import Scenario, GovSpendingCard


@pytest.fixture()
def pk():
    return load_pack(Path("packs/mini_slice/pack.yaml"))


def _sc(pk, cards=None):
    return Scenario(name="t", pack=pk.meta.name, seed=1,
                    horizon={"start_year": 2025, "years": 2}, cards=cards or [])


def test_ablation_identity_and_nonzero_for_positive_card(pk):
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    out = run_ablation(pk, _sc(pk, [card]), channel="substitution")
    for m, vals in out.items():
        assert vals["I"] == pytest.approx(vals["T"] - vals["A_k"], abs=1e-12)
    # 基线→反事实：总产出在首季被配给压住（T 反映在 ed_share 等上）；
    # 关闭替代通道会改变 Yact 增长 → 至少有一个指标 A_k 非零
    assert any(abs(v["A_k"]) > 1e-9 for v in out.values())


def test_ablation_matches_independent_runs(pk):
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    sc = _sc(pk, [card])
    cf = run_slice(pk, sc)
    ab = run_slice(pk, sc, ablation="substitution")
    b0 = run_slice(pk, _sc(pk, []))
    out = run_ablation(pk, sc, channel="substitution")
    m_cf, m_ab, m_0 = slice_metrics(cf), slice_metrics(ab), slice_metrics(b0)
    for k in m_cf:
        assert out[k]["T"] == pytest.approx(m_cf[k] - m_0[k], abs=1e-12)
        assert out[k]["A_k"] == pytest.approx(m_cf[k] - m_ab[k], abs=1e-12)


def test_ablation_y_total_zero_when_no_card(pk):
    # 无卡：y_total_end 在 cf 与经消融的 cf 中相同（均被需求钉在 Y0）→ T=A_k=0
    out = run_ablation(pk, _sc(pk, []), channel="substitution")
    v = out["y_total_end"]
    assert abs(v["T"]) < 1e-12 and abs(v["A_k"]) < 1e-12 and abs(v["I"]) < 1e-12
