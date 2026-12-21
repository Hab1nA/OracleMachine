from __future__ import annotations
import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="socsim", description="socsim 社会沙盘 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_validate = sub.add_parser("validate", help="校验场景卡（对指定参数包）")
    p_validate.add_argument("scenario")
    p_validate.add_argument("--packs-dir", default="packs")
    p_run = sub.add_parser("run", help="运行场景（M1：切片）")
    p_run.add_argument("scenario")
    p_run.add_argument("-o", "--out", default="runs/latest")
    p_run.add_argument("--packs-dir", default="packs")
    sub.add_parser("sensitivity", help="（M5 后实现）")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "validate":
        from pathlib import Path
        from socsim.pack import (ScenarioValidationError, find_pack_path, load_pack,
                                 load_scenario, validate_pack, validate_scenario)
        try:
            sc = load_scenario(Path(args.scenario))
            pk = load_pack(find_pack_path(Path(args.packs_dir), sc.pack))
            validate_pack(pk)
            warns = validate_scenario(sc, pk)
        except ScenarioValidationError as e:
            for msg in e.errors:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        for w in warns:
            print(f"WARN: {w}")
        print(f"OK: {args.scenario}（pack={pk.meta.name}）")
        return 0
    if args.cmd == "run":
        from pathlib import Path
        import json
        import polars as pl
        from socsim.accounting import InvariantViolation
        from socsim.pack import (ScenarioValidationError, find_pack_path, load_pack,
                                 load_scenario, validate_pack, validate_scenario)
        from socsim.runner import run_slice
        try:
            sc = load_scenario(Path(args.scenario))
            pk = load_pack(find_pack_path(Path(args.packs_dir), sc.pack))
            validate_pack(pk)
            validate_scenario(sc, pk)
        except ScenarioValidationError as e:
            for msg in e.errors:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        try:
            res = run_slice(pk, sc)
        except InvariantViolation as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 3
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
            return 4
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        cols: dict[str, object] = {"quarter": res.quarters}
        for key, arr in res.series.items():
            for j in range(arr.shape[1]):
                cols[f"{key}_{j}"] = arr[:, j].tolist()
        pl.DataFrame(cols).write_parquet(out / "results_meso.parquet")
        cfg_rec = {"hash": res.meta["config_hash"], "resolved_config": res.meta["resolved_config"]}
        (out / "resolved_config.json").write_text(
            json.dumps(cfg_rec, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        from socsim.report.build import build_report
        build_report(res, out)
        print(f"OK: run -> {out}  (config_hash={res.meta['config_hash'][:12]})")
        return 0
    print("sensitivity: M5 后实现", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
