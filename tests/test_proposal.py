from pathlib import Path

import pytest
import yaml

from socsim.cli import main
from socsim.pack import load_pack
from socsim.proposal import ModelProposal, load_proposal, validate_proposal


def _valid_dict(**kw):
    d = {
        "id": "p-001",
        "pack": "mini_slice",
        "kind": "parameter",
        "target": "sigma",
        "summary": "raise sigma prior",
        "evidence": [{"source": "test", "source_grade": "C", "note": ""}],
        "proposed_change": {"value": 1.1},
        "expected_effect": "more substitution",
        "test_plan": "rerun slice tests",
    }
    d.update(kw)
    return d


def test_proposal_valid_and_cli(tmp_path, capsys):
    p = tmp_path / "proposal.yaml"
    p.write_text(yaml.safe_dump(_valid_dict(), allow_unicode=True), encoding="utf-8")
    prop = load_proposal(p)
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    assert validate_proposal(prop, pk) == []
    code = main(["proposal", "validate", str(p), "--packs-dir", "packs"])
    assert code == 0
    assert "OK: proposal p-001" in capsys.readouterr().out


def test_proposal_unknown_targets_return_errors(tmp_path, capsys):
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    cases = [
        (_valid_dict(target="bogus_param"), "pack.params"),
        (_valid_dict(kind="card", target="policy.ubi"), "已实现卡片"),
        (_valid_dict(kind="observation", target="bogus_indicator"), "未知"),
        (_valid_dict(pack="other_pack"), "does not match"),
    ]
    for d, needle in cases:
        prop = ModelProposal(**d)
        errs = validate_proposal(prop, pk)
        assert any(needle in e for e in errs), (d, errs)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(_valid_dict(kind="card", target="policy.ubi"),
                                 allow_unicode=True), encoding="utf-8")
    code = main(["proposal", "validate", str(bad), "--packs-dir", "packs"])
    assert code == 2
    assert "ERROR:" in capsys.readouterr().err


def test_proposal_valid_card_and_observation_targets():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    for d in (_valid_dict(kind="card", target="policy.gov_spending"),
              _valid_dict(kind="observation", target="gdp_annual"),
              _valid_dict(kind="mechanism", target="new_mechanism"),
              _valid_dict(kind="ontology", target="industries")):
        assert validate_proposal(ModelProposal(**d), pk) == []


def test_proposal_schema_invalid(tmp_path):
    bad = tmp_path / "schema.yaml"
    bad.write_text(yaml.safe_dump(_valid_dict(evidence=[]), allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="proposal schema error"):
        load_proposal(bad)
    bad2 = tmp_path / "empty_change.yaml"
    bad2.write_text(yaml.safe_dump(_valid_dict(proposed_change={}), allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="proposed_change"):
        load_proposal(bad2)
    bad3 = tmp_path / "bad.yaml"
    bad3.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_proposal(bad3)
    bad4 = tmp_path / "keys.yaml"
    bad4.write_text("1: x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="keys must be strings"):
        load_proposal(bad4)
    assert main(["proposal", "validate", str(bad2), "--packs-dir", "packs"]) == 2
    assert main(["proposal", "validate", str(bad4), "--packs-dir", "packs"]) == 2
