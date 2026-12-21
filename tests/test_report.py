import json
import re
from pathlib import Path
import numpy as np
import pytest
from socsim.pack import load_pack, load_scenario
from socsim.runner import run_slice
from socsim.report.build import build_report, headline

DATA_RE = re.compile(r'<script id="socsim-data" type="application/json">(.*?)</script>', re.S)


def test_report_embeds_data_and_binds(tmp_path):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/01_slice_gov_spending.yaml"))
    res = run_slice(pk, sc)
    out = build_report(res, tmp_path / "run")
    html = out.read_text(encoding="utf-8")
    m = DATA_RE.search(html)
    assert m is not None
    payload = json.loads(m.group(1))
    hl = headline(res)
    assert payload["headline"].keys() == hl.keys()
    for k, v in hl.items():
        assert payload["headline"][k] == pytest.approx(v, rel=1e-12)
        assert f"<td>{k}</td>" in html
    assert payload["meta"]["config_hash"] == res.meta["config_hash"]
    assert "http://" not in html and "https://" not in html
    assert "socsim" in html.lower()


def test_headline_matches_series():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/00_slice_baseline.yaml"))
    res = run_slice(pk, sc)
    hl = headline(res)
    assert hl["y_total_0"] == pytest.approx(float(res.series["Y"][0].sum()))
    assert hl["y_total_end"] == pytest.approx(float(res.series["Y"][-1].sum()))
    assert hl["ed_share_mean"] == pytest.approx(
        float((res.series["ED"].sum(axis=1) / np.maximum(res.series["Yd"].sum(axis=1), 1e-12)).mean()))


def test_report_escapes_script_injection(tmp_path):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/01_slice_gov_spending.yaml"))
    evil = "A</script><script>alert(1)</script>"
    res = run_slice(pk, sc.model_copy(update={"name": evil}))
    out = build_report(res, tmp_path / "evil")
    html = out.read_text(encoding="utf-8")
    m = DATA_RE.search(html)
    assert m is not None
    payload = json.loads(m.group(1))
    assert payload["meta"]["scenario_name"] == evil
    assert html.count("<script") == 1
    assert "<script>alert(1)</script>" not in html

    res_ok = run_slice(pk, sc)
    html_ok = build_report(res_ok, tmp_path / "ok").read_text(encoding="utf-8")
    for k in headline(res_ok):
        assert f"<td>{k}</td>" in html_ok
