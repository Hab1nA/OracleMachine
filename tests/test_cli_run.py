import json
from pathlib import Path
import polars as pl
from socsim.cli import main


def test_cli_run_writes_artifacts(tmp_path):
    code = main(["run", "scenarios/examples/01_slice_gov_spending.yaml",
                 "-o", str(tmp_path / "run1"), "--packs-dir", "packs"])
    assert code == 0
    out = tmp_path / "run1"
    assert (out / "resolved_config.json").exists()
    df = pl.read_parquet(out / "results_meso.parquet")
    assert df.height == 8
    assert "quarter" in df.columns
    for col in ("Y_0", "Yd_0", "ED_0", "u_0", "xi_0"):
        assert col in df.columns
    cfg = json.loads((out / "resolved_config.json").read_text(encoding="utf-8"))
    assert len(cfg["hash"]) == 64


def test_cli_run_bad_scenario_returns_2(tmp_path):
    import yaml
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"name": "b", "pack": "mini_slice", "horizon": {"start_year": 2025, "years": 0}}),
                   encoding="utf-8")
    assert main(["run", str(bad), "-o", str(tmp_path / "o"), "--packs-dir", "packs"]) == 2


def test_cli_run_invariant_violation_returns_3(tmp_path, monkeypatch, capsys):
    import socsim.runner as runner
    from socsim.accounting import Check, InvariantViolation

    def boom(pk, sc):
        raise InvariantViolation([Check("I4", 1.0)], 0)

    monkeypatch.setattr(runner, "run_slice", boom)
    code = main(["run", "scenarios/examples/01_slice_gov_spending.yaml",
                 "-o", str(tmp_path / "o3"), "--packs-dir", "packs"])
    assert code == 3
    assert "ERROR:" in capsys.readouterr().err


def test_cli_run_runtime_error_returns_4(tmp_path, monkeypatch, capsys):
    import socsim.runner as runner

    def boom(pk, sc):
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "run_slice", boom)
    code = main(["run", "scenarios/examples/01_slice_gov_spending.yaml",
                 "-o", str(tmp_path / "o4"), "--packs-dir", "packs"])
    assert code == 4
    assert "ERROR: RuntimeError: boom" in capsys.readouterr().err
