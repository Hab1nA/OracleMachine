"""用 LLM 生成 ModelProposal YAML（只提案，不执行、不合并）。

用法（仓库根目录）：
    uv run python scripts/propose_with_llm.py mini_slice parameter sigma \
        --context-file context.txt -o out/proposal.yaml --packs-dir packs

    # 只查看 prompt，不调用 LLM
    uv run python scripts/propose_with_llm.py mini_slice parameter sigma \
        --context-file context.txt --dry-run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROPOSAL_KINDS = ("parameter", "card", "mechanism", "ontology", "observation")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="用 LLM 生成经校验的 ModelProposal YAML（不执行/不合并）")
    ap.add_argument("pack", help="参数包名称（如 mini_slice）")
    ap.add_argument("kind", help="proposal kind: " + "|".join(PROPOSAL_KINDS))
    ap.add_argument("target", help="提案目标（参数名/卡片类型/指标名等）")
    ap.add_argument("context_file", nargs="?", help="上下文文本文件路径")
    ap.add_argument("--context-file", dest="context_file_opt", default=None,
                    help="上下文文本文件路径（与位置参数等价）")
    ap.add_argument("-o", "--out", default=None, help="输出 YAML 路径（--dry-run 时可省略）")
    ap.add_argument("--dry-run", action="store_true", help="只打印 prompt，不调用 LLM")
    ap.add_argument("--packs-dir", default="packs", help="参数包根目录")
    return ap


def _target_errors(pack, kind: str, target: str) -> list[str]:
    from socsim.replay import INDICATORS
    from socsim.schema import IMPLEMENTED_CARDS

    errs: list[str] = []
    if kind == "parameter" and target not in pack.params:
        errs.append(f"target parameter {target!r} 不在 pack.params")
    elif kind == "card" and target not in IMPLEMENTED_CARDS:
        errs.append(f"target card {target!r} 不是当前已实现卡片 {sorted(IMPLEMENTED_CARDS)}")
    elif kind == "observation" and target not in INDICATORS:
        errs.append(f"target observation indicator {target!r} 未知")
    return errs


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    from socsim.llm_proposal import (LLMConfigError, LLMRequestError, build_prompt,
                                     draft_proposal, write_proposal)
    from socsim.pack import find_pack_path, load_pack, validate_pack

    if args.kind not in PROPOSAL_KINDS:
        print(f"ERROR: invalid kind {args.kind!r}; expected one of {PROPOSAL_KINDS}",
              file=sys.stderr)
        return 2

    context_path = args.context_file_opt or args.context_file
    if not context_path:
        print("ERROR: context-file is required", file=sys.stderr)
        return 2

    try:
        pack_path = find_pack_path(Path(args.packs_dir), args.pack)
        pack = load_pack(pack_path)
        validate_pack(pack)
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    target_errs = _target_errors(pack, args.kind, args.target)
    if target_errs:
        for msg in target_errs:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    try:
        context_text = Path(context_path).read_text(encoding="utf-8")
    except OSError as e:
        print(f"ERROR: cannot read context file {context_path}: {e}", file=sys.stderr)
        return 4

    if args.dry_run:
        print(build_prompt(pack, args.kind, args.target, context_text), end="")
        return 0

    if not args.out:
        print("ERROR: -o/--out is required unless --dry-run", file=sys.stderr)
        return 2

    try:
        proposal = draft_proposal(pack, args.kind, args.target, context_text)
    except (LLMConfigError, LLMRequestError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 4
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 4

    try:
        out_path = write_proposal(proposal, args.out)
    except OSError as e:
        print(f"ERROR: cannot write proposal {args.out}: {e}", file=sys.stderr)
        return 4

    print(f"OK: proposal {proposal.id}（{proposal.kind} -> {proposal.target}, "
          f"pack={pack.meta.name}）-> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
