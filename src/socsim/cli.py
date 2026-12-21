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
        print("validate: 尚未实现（Task 3）", file=sys.stderr)
        return 4
    if args.cmd == "run":
        print("run: 尚未实现（Task 11）", file=sys.stderr)
        return 4
    print("sensitivity: M5 后实现", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
