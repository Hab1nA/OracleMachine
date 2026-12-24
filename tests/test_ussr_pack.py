from pathlib import Path

import numpy as np
import pytest

from socsim.cells import Grid, calibrate
from socsim.meso import run_meso
from socsim.pack import load_pack, load_scenario, validate_pack, validate_scenario
from socsim.report.build import build_report
from socsim.runner import run_slice


PACK = Path("packs/ussr_1922/pack.yaml")
SCENARIO = Path("scenarios/examples/07_ussr_1922_baseline.yaml")


def test_ussr_pack_validates_and_anchors():
    pk = load_pack(PACK)
    validate_pack(pk)
    assert pk.meta.name == "ussr_1922" and pk.meta.base_year == 1922
    assert pk.meta.schema_version == 2
    assert pk.meta.version == "0.5"
    assert len(pk.industries) == 10 and len(pk.occupations) == 12
    rb = pk.data.realism
    assert rb is not None and rb.peasant_industry == "农业与林业"
    # 二元结构：正式网格 + 小农家庭 = 1922 年 6000 万就业
    formal_emp = float(np.asarray(pk.data.employment).sum())
    total_emp = formal_emp + rb.peasant_labor_0
    assert formal_emp > 0 and rb.peasant_labor_0 > 0
    assert total_emp == pytest.approx(6000.0, rel=1e-6)
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    # 总产出锚点 = 正式部门 + 小农家庭产出
    assert float(b.Y0.sum()) + rb.peasant_output_0 == pytest.approx(343.335, rel=1e-4)
    p = {k: v.value for k, v in pk.params.items()}
    assert float((g.w0 * g.L0).sum() / b.Y0.sum()) == pytest.approx(0.50, abs=2e-3)
    assert p["ai_share_0"] == pytest.approx(0.002)
    assert p["g_share"] == pytest.approx(0.12)
    assert p["sigma_L"] < 1.0  # 职业结构刚性（避免劳动需求的非凸跳动）
    assert pk.data.demography.pop_0 == pytest.approx(8200.0)
    assert pk.data.demography.lfpr_base == pytest.approx(0.7437, abs=2e-3)
    assert pk.data.ownership is not None and abs(sum(pk.data.ownership.state) / 10 - 0.40) < 1e-9
    # M2.6：Engel 结构需求与政府支出构成（C 级一般理论先验，非 1922 后拟合）
    assert pk.data.demand.G_share[0] < 0.15
    assert pk.data.consumption.beta[0] < 0.25
    assert sum(pk.data.consumption.beta[5:]) > 0.50
    assert sum(pk.data.consumption.beta) == pytest.approx(1.0)
    assert all(g > 0.0 for g in pk.data.consumption.gamma)
    # M2.7：家庭债务存量参数（初始 0，上限 0.60×年化可支配收入）与利润—投资渠道
    assert rb.household_debt_0_to_gdp == pytest.approx(0.0)
    assert rb.household_debt_limit_ratio == pytest.approx(0.60)
    assert rb.investment_profit_sensitivity == pytest.approx(0.8)
    assert rb.profit_share_target == pytest.approx(0.42)
    # M2.8：家庭金融资产（初始 0，存款利率 = 0.5×市场利率 r，财富年消费率 4%，季度储蓄率目标 1%）
    assert rb.household_assets_0_to_gdp == pytest.approx(0.0)
    assert rb.household_asset_interest_share == pytest.approx(0.5)
    assert rb.household_wealth_consumption_rate_annual == pytest.approx(0.04)
    assert rb.household_asset_erosion_coef == pytest.approx(0.0)
    assert rb.household_saving_rate_target == pytest.approx(0.01)
    assert rb.household_saving_rate_transition_years == pytest.approx(8.0)


def test_ussr_slice_and_meso_run(tmp_path):
    pk = load_pack(PACK)
    sc = load_scenario(SCENARIO)
    validate_scenario(sc, pk, engine="slice")
    validate_scenario(sc, pk, engine="meso")
    r1 = run_slice(pk, sc)
    assert all(c.ok for _q, ch in r1.checks for c in ch)
    r2 = run_meso(pk, sc)
    assert r2.meta["engine"] == "meso_realism"
    assert all(c.ok for _q, ch in r2.checks for c in ch)
    assert np.all(np.isfinite(r2.series["Y"])) and np.all(r2.series["Y"] > 0)
    assert np.allclose(r2.series["p"], 1.0)  # M2.5 固定相对价格实际量模型
    th = r2.meta["theory_v02"]
    assert th["available"] and th["labor_hours_total"] > 0
    html = build_report(r2, tmp_path / "ussr").read_text(encoding="utf-8")
    assert "理论 v0.2" in html and "http://" not in html and "https://" not in html
