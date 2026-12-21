import json
import re
from pathlib import Path

import numpy as np
import pytest

from socsim.cells import Grid, calibrate
from socsim.mechanisms.production import SwitchState, evaluate
from socsim.pack import load_pack, load_scenario, validate_pack, validate_scenario
from socsim.report.build import build_report, headline
from socsim.runner import run_slice

PACK = Path("packs/china_coarse/pack.yaml")


@pytest.fixture()
def pk():
    return load_pack(PACK)


def test_china_pack_validates_with_10x12(pk):
    validate_pack(pk)
    assert pk.meta.name == "china_coarse"
    assert len(pk.industries) == 10 and len(pk.occupations) == 12
    x = np.asarray(pk.data.exposure)
    assert x.shape == (10, 12) and np.all((x >= 0.02) & (x <= 0.98))
    assert abs(sum(pk.data.demand.G_share) - 1.0) < 1e-6
    free = [n for n, p in pk.params.items() if p.cls.value == "free"]
    assert len(free) == 19


def test_employment_margins_and_totals(pk):
    L = np.asarray(pk.data.employment)
    assert L.shape == (10, 12) and np.all(L > 0)
    assert L.sum() == pytest.approx(73439.0, rel=1e-6)          # 2024 年全国就业 73,439 万
    ind_share = L.sum(axis=1) / L.sum()
    assert ind_share[0] == pytest.approx(0.2056, abs=0.005)     # 农林牧渔（七普结构）
    assert ind_share[1] == pytest.approx(0.1980, abs=0.005)     # 制造+采矿+电力
    occ_share = L.sum(axis=0) / L.sum()
    assert occ_share[10] == pytest.approx(0.2579, abs=0.005)    # 生产制造/建筑/运输操作
    assert occ_share[9] == pytest.approx(0.2053, abs=0.005)     # 农林牧渔生产


def test_calibration_anchors(pk):
    g = Grid.from_pack(pk)
    b = calibrate(pk, g)
    p = {k: v.value for k, v in pk.params.items()}
    assert np.allclose(b.omega, p["ai_share_0"], rtol=1e-12)
    assert np.allclose(b.Y0, b.V_F)
    labor_share = float((g.w0 * g.L0).sum() / b.Y0.sum())
    assert labor_share == pytest.approx(0.52, abs=0.002)                  # 劳动报酬份额锚
    assert float(b.Y0.sum()) == pytest.approx(1349083.5 / 4, rel=1e-4)    # 2024 GDP 季度化
    assert np.all(b.psi > 0) and np.all(b.psi < 1)
    assert np.all(b.KC0 > 0) and np.all(b.KA0 > 0)


def test_china_base_kkt_conditions_hold(pk):
    g = Grid.from_pack(pk)
    b = calibrate(pk, g)
    p = {k: v.value for k, v in pk.params.items()}
    ni, no = g.L0.shape
    ad_prev = np.full(ni, b.ad0)

    def y_act(L, KC):
        return evaluate(g, b, p, L, KC, b.KA0.copy(), p["theta0"], ad_prev, SwitchState())["Y_act"]

    h = 1e-6
    ratios_L = []
    for i in range(ni):
        for o in range(no):
            Lp = g.L0.copy(); Lm = g.L0.copy()
            Lp[i, o] += h * g.L0[i, o]; Lm[i, o] -= h * g.L0[i, o]
            d = (y_act(Lp, b.KC0.copy()) - y_act(Lm, b.KC0.copy())) / (2 * h * g.L0[i, o])
            ratios_L.append(d[i] / g.w0[i, o])
    ratios_L = np.array(ratios_L)
    ratios_K = []
    for i in range(ni):
        hp = np.zeros(ni); hm = np.zeros(ni)
        hp[i] = h * b.KC0[i]; hm[i] = h * b.KC0[i]
        d = (y_act(g.L0.copy(), b.KC0 + hp) - y_act(g.L0.copy(), b.KC0 - hm)) / (2 * h * b.KC0[i])
        ratios_K.append(d[i] / b.r_C)
    all_ratios = np.concatenate([ratios_L, ratios_K])
    assert np.max(np.abs(all_ratios / all_ratios.mean() - 1.0)) < 1e-5


def test_china_slice_baseline_runs(pk):
    sc = load_scenario(Path("scenarios/examples/03_china_baseline.yaml"))
    validate_scenario(sc, pk)
    res = run_slice(pk, sc)
    for _q, checks in res.checks:
        assert all(c.ok for c in checks)
    assert np.allclose(res.series["Yd"][0], res.series["Yact"][0], rtol=1e-12)
    assert np.allclose(res.series["u"][0], 1.0)
    assert np.allclose(res.series["xi"][0], 1.0)
    assert float(res.series["Y"][0].sum()) == pytest.approx(1349083.5 / 4, rel=1e-4)


def test_china_gov_spending_rations(pk):
    sc = load_scenario(Path("scenarios/examples/04_china_gov_spending.yaml"))
    res = run_slice(pk, sc)
    for _q, checks in res.checks:
        assert all(c.ok for c in checks)
    assert float(res.series["ED"][0].sum()) > 0
    assert np.all(res.series["xi"][0] < 1.0)
    assert float(res.series["Gr"][0].sum()) < float(res.series["G_plan"][0].sum())


def test_china_report_builds(pk, tmp_path):
    sc = load_scenario(Path("scenarios/examples/03_china_baseline.yaml"))
    res = run_slice(pk, sc)
    out = build_report(res, tmp_path / "run")
    html = out.read_text(encoding="utf-8")
    assert 'id="socsim-data"' in html
    assert "http://" not in html and "https://" not in html
    m = re.search(r'<script id="socsim-data" type="application/json">(.*?)</script>', html, re.S)
    payload = json.loads(m.group(1))
    assert payload["headline"]["y_total_0"] == pytest.approx(headline(res)["y_total_0"], rel=1e-12)
