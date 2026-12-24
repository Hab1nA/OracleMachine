import json
import re
from pathlib import Path

import pytest

import socsim
from socsim.cli import main
from socsim.pack import load_pack, load_scenario
from socsim.replay import (Observation, ObservationSet, evaluate_replay,
                           load_observations, run_replay, validate_observation_set)
from socsim.runner import run_slice
from socsim.schema import GovSpendingCard, Scenario


def _obs_set(pack_name, observations):
    return ObservationSet(name="synth", pack=pack_name,
                          observations=[Observation(**o) for o in observations])


def _o(**kw):
    base = dict(indicator="gdp_annual", period="2025", value=1.0, unit="亿元/年",
                source="test", source_grade="C", split="calibration", model_support="active",
                note="")
    base.update(kw)
    return base


def test_china_2024_base_replay():
    pk = load_pack(Path("packs/china_coarse/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/06_china_replay_2024.yaml"))
    obs = load_observations(Path("packs/china_coarse/history/2024_base.yaml"))
    assert validate_observation_set(obs, pk) == []
    res, rr = run_replay(pk, sc, obs)
    assert rr.observations_hash and len(rr.observations_hash) == 64
    assert rr.config_hash == res.meta["config_hash"]
    cal = rr.summary["calibration"]
    assert cal["n_total"] == 14 and cal["n_compared"] == 14 and cal["n_pending"] == 0
    assert cal["mean_rel_error"] < 5e-4 and cal["max_rel_error"] < 1e-3
    assert cal["sign_match_rate"] == 1.0
    hold = rr.summary["holdout"]
    assert hold["n_total"] == 5 and hold["n_compared"] == 0 and hold["n_pending"] == 5
    assert all(r["status"] == "pending_model" for r in rr.rows if r["split"] == "holdout")
    assert rr.rank_corr and rr.rank_corr[0]["rank_corr"] > 0.999
    # 确定性 + 观测不可变
    before = obs.model_dump(mode="json")
    _, rr2 = run_replay(pk, sc, obs)
    assert rr2.to_dict() == rr.to_dict()
    assert obs.model_dump(mode="json") == before


def test_replay_exact_and_mismatch_metrics():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/00_slice_baseline.yaml"))
    res = run_slice(pk, sc)
    model_gdp = float(res.series["Y"][0].sum() * 4.0)
    obs = _obs_set("mini_slice", [_o(value=model_gdp)])
    rr = evaluate_replay(res, obs, pk)
    row = rr.rows[0]
    assert row["status"] == "compared"
    assert row["value_model"] == pytest.approx(model_gdp, rel=1e-12)
    assert row["rel_error"] == pytest.approx(0.0, abs=1e-12)
    assert row["abs_error"] == pytest.approx(0.0, abs=1e-12)
    assert row["sign_match"] is True

    bad_value = model_gdp * 1.2
    rr = evaluate_replay(res, _obs_set("mini_slice", [_o(value=bad_value)]), pk)
    assert rr.rows[0]["rel_error"] == pytest.approx(0.2 / 1.2, abs=1e-9)
    assert rr.rows[0]["abs_error"] == pytest.approx(0.2 * model_gdp, abs=1e-6)
    assert rr.rows[0]["abs_error"] >= 0.0


def test_replay_pending_and_missing_period_are_not_compared():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/00_slice_baseline.yaml"))
    res = run_slice(pk, sc)
    obs = _obs_set("mini_slice", [
        _o(indicator="unemployment_rate", value=5.0, unit="%", split="holdout",
           model_support="pending"),
        _o(period="2030", value=123.0),
    ])
    rr = evaluate_replay(res, obs, pk)
    by_ind = {r["indicator"]: r for r in rr.rows}
    assert by_ind["unemployment_rate"]["status"] == "pending_model"
    assert by_ind["unemployment_rate"]["value_model"] is None
    assert by_ind["gdp_annual"]["status"] == "missing_period"
    assert rr.summary["calibration"]["n_missing_period"] == 1
    assert rr.summary["calibration"]["n_compared"] == 0
    assert rr.summary["holdout"]["n_pending"] == 1


def test_replay_quarter_period_alignment():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    card = GovSpendingCard(type="policy.gov_spending", delta_gdp_share=0.05, start_year=2025)
    sc = Scenario(name="q", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 1}, cards=[card])
    res = run_slice(pk, sc)
    val = float(res.series["Y"][1].sum() * 4.0)  # 2025Q2
    obs = _obs_set("mini_slice", [_o(period="2025Q2", value=val)])
    rr = evaluate_replay(res, obs, pk)
    assert rr.rows[0]["status"] == "compared"
    assert rr.rows[0]["value_model"] == pytest.approx(val, rel=1e-12)
    assert rr.rows[0]["rel_error"] == pytest.approx(0.0, abs=1e-12)
    assert rr.summary["calibration"]["n_compared"] == 1


def test_replay_industry_share_rank_corr():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/00_slice_baseline.yaml"))
    res = run_slice(pk, sc)
    shares = res.series["Y"][0] / res.series["Y"][0].sum()
    obs = _obs_set("mini_slice", [
        _o(indicator="industry_value_share", unit="share (0-1)", industry=ind,
           value=float(shares[j]))
        for j, ind in enumerate(pk.industries)
    ])
    rr = evaluate_replay(res, obs, pk)
    assert len(rr.rank_corr) == 1
    assert rr.rank_corr[0]["rank_corr"] == pytest.approx(1.0, abs=1e-12)
    assert all(r["status"] == "compared" for r in rr.rows)


def test_replay_observation_validation_errors():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    cases = [
        _o(indicator="bogus"),
        _o(unit="wrong"),
        _o(indicator="industry_value_share", unit="share (0-1)"),  # missing industry
        _o(indicator="industry_value_share", unit="share (0-1)", industry="nope"),
        _o(industry="agri"),  # industry not allowed for gdp_annual
    ]
    for o in cases:
        errs = validate_observation_set(_obs_set("mini_slice", [o]), pk)
        assert errs, o
    # active 的 unemployment_rate 在 M1 缺该序列时降级为 pending_model，不报校验错
    res_m1 = run_slice(pk, load_scenario(Path("scenarios/examples/00_slice_baseline.yaml")))
    obs_u = _obs_set("mini_slice", [_o(indicator="unemployment_rate", unit="%", value=5.3)])
    rr_u = evaluate_replay(res_m1, obs_u, pk)
    assert rr_u.rows[0]["status"] == "pending_model"
    obs = _obs_set("mini_slice", [
        _o(period="2025"), _o(period="2025"),
    ])
    assert any("重复" in e for e in validate_observation_set(obs, pk))
    with pytest.raises(ValueError, match="observations validation failed"):
        evaluate_replay(run_slice(pk, load_scenario(Path("scenarios/examples/00_slice_baseline.yaml"))), obs, pk)


def test_cli_replay_writes_artifacts_and_report(tmp_path):
    out = tmp_path / "rep"
    code = main(["replay", "scenarios/examples/06_china_replay_2024.yaml",
                 "packs/china_coarse/history/2024_base.yaml",
                 "-o", str(out), "--packs-dir", "packs"])
    assert code == 0
    for name in ("replay.json", "report.html", "results_meso.parquet", "resolved_config.json"):
        assert (out / name).exists(), name
    rep = json.loads((out / "replay.json").read_text(encoding="utf-8"))
    assert rep["summary"]["calibration"]["n_compared"] == 14
    cfg = json.loads((out / "resolved_config.json").read_text(encoding="utf-8"))
    manifest = cfg["manifest"]
    assert manifest["socsim_version"] == socsim.__version__
    assert manifest["observations_hash"] == rep["observations_hash"]
    assert manifest["pack_name"] == "china_coarse"
    assert manifest["pack_version"] == load_pack(Path("packs/china_coarse/pack.yaml")).meta.version
    assert manifest["theory_commitment"] == "marxian_v1"
    assert manifest["config_hash"] == cfg["hash"]
    assert manifest["seed"] == 42 and manifest["n_quarters"] == 4
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "历史回放对照（非验证）" in html
    assert "校准锚点" in html and "留出" in html and "待模型支持" in html
    assert "http://" not in html and "https://" not in html
    assert html.count("<script") == 1
    m = re.search(r'<script id="socsim-data" type="application/json">(.*?)</script>', html, re.S)
    payload = json.loads(m.group(1))
    assert payload["replay"]["summary"]["calibration"]["n_compared"] == 14
    assert payload["theory"]["value_choice_params"]


def test_cli_replay_nonstring_keys_and_write_error(tmp_path, capsys):
    bad = tmp_path / "keys.yaml"
    bad.write_text("1: x\n", encoding="utf-8")
    assert main(["replay", "scenarios/examples/00_slice_baseline.yaml", str(bad),
                 "-o", str(tmp_path / "o"), "--packs-dir", "packs"]) == 2
    assert "ERROR:" in capsys.readouterr().err
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    assert main(["replay", "scenarios/examples/06_china_replay_2024.yaml",
                 "packs/china_coarse/history/2024_base.yaml",
                 "-o", str(blocker), "--packs-dir", "packs"]) == 4
    assert "ERROR:" in capsys.readouterr().err


def test_cli_replay_bad_observations_returns_2(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\npack: mini_slice\nobservations:\n  - indicator: nope\n"
                   "    period: '2025'\n    value: 1\n    unit: x\n    source: t\n"
                   "    source_grade: C\n", encoding="utf-8")
    code = main(["replay", "scenarios/examples/00_slice_baseline.yaml", str(bad),
                 "-o", str(tmp_path / "o"), "--packs-dir", "packs"])
    assert code == 2
    assert "ERROR:" in capsys.readouterr().err
