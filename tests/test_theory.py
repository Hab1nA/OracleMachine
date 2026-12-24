import json
import re
from pathlib import Path

import numpy as np
import pytest

from socsim.ablation import run_ablation
from socsim.pack import load_pack, load_scenario, validate_pack
from socsim.report.build import build_report
from socsim.runner import run_slice
from socsim.schema import GovSpendingCard, Scenario


def test_china_h_base_and_labor_hours_ledger():
    pk = load_pack(Path("packs/china_coarse/pack.yaml"))
    assert pk.meta.theory_commitment == "marxian_v1"
    h = pk.params["h_base"]
    assert h.value == pytest.approx(44.0) and h.value_choice is True
    assert h.cls.value == "fixed"
    sc = load_scenario(Path("scenarios/examples/03_china_baseline.yaml"))
    res = run_slice(pk, sc)
    L_total = float(np.asarray(pk.data.employment).sum())
    expected = 13.0 * float(h.value) * L_total
    assert res.series["H"].shape == (8, 1)
    assert float(res.series["H"][0, 0]) == pytest.approx(expected, rel=1e-12)
    assert np.allclose(res.series["H"], expected)


def test_validate_pack_rejects_nonpositive_h_base():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    bad = pk.model_copy(deep=True)
    bad.params["h_base"].value = 0.0
    with pytest.raises(ValueError, match="h_base"):
        validate_pack(bad)


def test_complementarity_ablation_channel_identity():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    sc = Scenario(name="abl", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 2}, cards=[card])
    out = run_ablation(pk, sc, channel="complementarity")
    for vals in out.values():
        assert vals["I"] == pytest.approx(vals["T"] - vals["A_k"], abs=1e-12)
    assert any(abs(v["A_k"]) > 1e-9 for v in out.values())
    # 与 substitution 通道独立可调用
    out2 = run_ablation(pk, sc, channel="substitution")
    assert set(out) == set(out2)


def test_report_theory_section_and_value_choices(tmp_path):
    pk = load_pack(Path("packs/china_coarse/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/03_china_baseline.yaml"))
    res = run_slice(pk, sc)
    out = build_report(res, tmp_path / "run")
    html = out.read_text(encoding="utf-8")
    assert "理论承诺与价值选择" in html and "marxian_v1" in html
    assert "h_base" in html
    m = re.search(r'<script id="socsim-data" type="application/json">(.*?)</script>', html, re.S)
    payload = json.loads(m.group(1))
    th = payload["theory"]
    assert th["commitment"] == "marxian_v1"
    assert any(p["name"] == "h_base" for p in th["value_choice_params"])
    assert th["accounts"]["labor_share_end"] == pytest.approx(0.52, abs=2e-3)
    assert th["accounts"]["capital_share_end"] == pytest.approx(0.48, abs=2e-3)
    assert th["accounts"]["labor_hours_end_wan"] > 0
