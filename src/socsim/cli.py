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
        print("run: 尚未实现（Task 11）", file=sys.stderr)
        return 4
    print("sensitivity: M5 后实现", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
