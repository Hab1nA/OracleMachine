import copy
import pytest
import yaml
from pathlib import Path
from socsim.pack import (
    ScenarioValidationError, load_pack, load_scenario, validate_pack, validate_scenario,
    annual_to_quarter_rate, annual_to_quarter_amount, monthly_to_quarter_amount,
)

PACKS = Path("packs")


def _mini_pack():
    return load_pack(PACKS / "mini_slice" / "pack.yaml")


def _valid_scenario_dict():
    return {
        "name": "t", "pack": "mini_slice", "seed": 1,
        "horizon": {"start_year": 2025, "years": 2},
        "cards": [{"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 2026}],
    }


def test_load_mini_pack_and_validate():
    pack = _mini_pack()
    assert pack.meta.name == "mini_slice"
    assert len(pack.industries) == 3 and len(pack.occupations) == 6
    validate_pack(pack)


def test_pack_registry_requires_exactly_19_free():
    pack = _mini_pack()
    bad = copy.deepcopy(pack)
    bad.params.pop("sigma")
    with pytest.raises(ValueError, match="free"):
        validate_pack(bad)


def test_validate_scenario_ok_and_warns_long_horizon():
    pack = _mini_pack()
    from socsim.schema import Scenario
    sc = Scenario(**{**_valid_scenario_dict(), "horizon": {"start_year": 2025, "years": 25}})
    warns = validate_scenario(sc, pack)
    assert any("20" in w for w in warns)


def test_validate_scenario_collects_all_errors():
    from socsim.schema import Scenario
    pack = _mini_pack()
    d = _valid_scenario_dict()
    d["cards"] = [
        {"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 1999},
        {"type": "policy.ubi", "amount_monthly_real": 100, "start_year": 2026},
    ]
    with pytest.raises(ScenarioValidationError) as ei:
        validate_scenario(Scenario(**d), pack)
    errs = ei.value.errors
    assert len(errs) >= 2
    assert any("start_year" in e for e in errs)
    assert any("ubi" in e for e in errs)


def test_validate_scenario_wrong_pack_name():
    from socsim.schema import Scenario
    pack = _mini_pack()
    d = _valid_scenario_dict(); d["pack"] = "other"
    with pytest.raises(ScenarioValidationError, match="pack"):
        validate_scenario(Scenario(**d), pack)


def test_frequency_helpers():
    assert abs(annual_to_quarter_rate(0.05) - (1.05 ** 0.25 - 1)) < 1e-15
    assert annual_to_quarter_amount(100.0) == 25.0
    assert monthly_to_quarter_amount(1000.0) == 3000.0


def test_cli_validate_exit_codes(tmp_path, capsys):
    from socsim.cli import main
    sc = tmp_path / "s.yaml"
    sc.write_text(yaml.safe_dump(_valid_scenario_dict(), allow_unicode=True), encoding="utf-8")
    code = main(["validate", str(sc), "--packs-dir", str(PACKS)])
    assert code == 0
    out = capsys.readouterr().out
    assert "OK" in out
    bad = tmp_path / "bad.yaml"
    d = _valid_scenario_dict(); d["horizon"]["years"] = 201
    bad.write_text(yaml.safe_dump(d), encoding="utf-8")
    assert main(["validate", str(bad), "--packs-dir", str(PACKS)]) == 2


@pytest.mark.parametrize("content", ["name: [unclosed\n", "", "- a\n- b\n"])
@pytest.mark.parametrize("cmd", ["validate", "run"])
def test_cli_bad_yaml_returns_2(tmp_path, content, cmd):
    from socsim.cli import main
    f = tmp_path / "bad.yaml"
    f.write_text(content, encoding="utf-8")
    if cmd == "validate":
        code = main(["validate", str(f), "--packs-dir", str(PACKS)])
    else:
        code = main(["run", str(f), "-o", str(tmp_path / "out"), "--packs-dir", str(PACKS)])
    assert code == 2


@pytest.mark.parametrize("content", ["name: [unclosed\n", "", "- a\n- b\n"])
def test_load_pack_bad_yaml_raises_value_error(tmp_path, content):
    f = tmp_path / "pack.yaml"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_pack(f)


@pytest.mark.parametrize("content", ["name: [unclosed\n", "", "- a\n- b\n"])
def test_load_scenario_bad_yaml_raises_validation_error(tmp_path, content):
    f = tmp_path / "scenario.yaml"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(ScenarioValidationError):
        load_scenario(f)


def test_validate_pack_rejects_unknown_param_key():
    from socsim.schema import Param
    pack = _mini_pack()
    bad = pack.model_copy(deep=True)
    bad.params["bogus_param"] = Param(**{"class": "fixed", "value": 0.1, "frequency": "n/a",
                                         "source": "test", "source_grade": "C"})
    with pytest.raises(ValueError, match="bogus_param"):
        validate_pack(bad)


def test_validate_pack_rejects_ai_share_out_of_domain():
    pack = _mini_pack()
    bad = pack.model_copy(deep=True)
    bad.params["ai_share_0"].value = 1.0
    with pytest.raises(ValueError, match="ai_share_0"):
        validate_pack(bad)


@pytest.mark.parametrize("name,value", [
    ("ai_share_0", 0.0), ("q_A0", 0.0), ("theta0", 0.0),
    ("r", -0.05), ("delta_C", -0.01), ("delta_A", -0.01),
])
def test_validate_pack_domain_checks(name, value):
    pack = _mini_pack()
    bad = pack.model_copy(deep=True)
    bad.params[name].value = value
    with pytest.raises(ValueError, match=name):
        validate_pack(bad)


def test_validate_scenario_rejects_counterfactuals(tmp_path):
    from socsim.cli import main
    from socsim.schema import Scenario
    pack = _mini_pack()
    d = _valid_scenario_dict()
    d["counterfactuals"] = [{"name": "cf", "cards": []}]
    with pytest.raises(ScenarioValidationError, match="counterfactuals"):
        validate_scenario(Scenario(**d), pack)
    sc = tmp_path / "cf.yaml"
    sc.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    assert main(["validate", str(sc), "--packs-dir", str(PACKS)]) == 2


def test_validate_scenario_horizon_is_half_open():
    from socsim.schema import Scenario
    pack = _mini_pack()
    d = _valid_scenario_dict()
    d["horizon"] = {"start_year": 2025, "years": 2}
    d["cards"] = [{"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 2027}]
    with pytest.raises(ScenarioValidationError, match="start_year"):
        validate_scenario(Scenario(**d), pack)
    d["cards"][0]["start_year"] = 2026
    validate_scenario(Scenario(**d), pack)


def test_cli_validate_rejects_pack_path_traversal(tmp_path):
    from socsim.cli import main
    d = _valid_scenario_dict(); d["pack"] = "../evil"
    sc = tmp_path / "evil.yaml"
    sc.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    assert main(["validate", str(sc), "--packs-dir", str(PACKS)]) == 2
