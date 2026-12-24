from __future__ import annotations
import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="socsim", description="socsim 社会沙盘 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_validate = sub.add_parser("validate", help="校验场景卡（对指定参数包）")
    p_validate.add_argument("scenario")
    p_validate.add_argument("--packs-dir", default="packs")
    p_validate.add_argument("--engine", choices=("slice", "meso"), default="slice")
    p_run = sub.add_parser("run", help="运行场景（默认 M1 切片；--engine meso 运行 M2 中观）")
    p_run.add_argument("scenario")
    p_run.add_argument("-o", "--out", default="runs/latest")
    p_run.add_argument("--packs-dir", default="packs")
    p_run.add_argument("--engine", choices=("slice", "meso"), default="slice")
    p_replay = sub.add_parser("replay", help="历史回放：运行场景并与观测比对")
    p_replay.add_argument("scenario")
    p_replay.add_argument("observations")
    p_replay.add_argument("-o", "--out", default="runs/replay")
    p_replay.add_argument("--packs-dir", default="packs")
    p_replay.add_argument("--engine", choices=("slice", "meso"), default="slice")
    p_prop = sub.add_parser("proposal", help="模型提案校验（不执行/不合并）")
    p_prop_sub = p_prop.add_subparsers(dest="proposal_cmd", required=True)
    p_pv = p_prop_sub.add_parser("validate", help="校验提案文件")
    p_pv.add_argument("file")
    p_pv.add_argument("--packs-dir", default="packs")
    sub.add_parser("sensitivity", help="（M5 后实现）")
    return ap


def _write_artifacts(res, sc, pk, out, observations_hash: str | None = None) -> None:
    from pathlib import Path
    import json
    import polars as pl
    from socsim.runner import run_manifest
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cols: dict[str, object] = {"quarter": res.quarters}
    for key, arr in res.series.items():
        for j in range(arr.shape[1]):
            cols[f"{key}_{j}"] = arr[:, j].tolist()
    pl.DataFrame(cols).write_parquet(out / "results_meso.parquet")
    cfg_rec = {
        "hash": res.meta["config_hash"],
        "resolved_config": res.meta["resolved_config"],
        "manifest": run_manifest(pk, sc, res, observations_hash=observations_hash),
    }
    (out / "resolved_config.json").write_text(
        json.dumps(cfg_rec, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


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
            warns = validate_scenario(sc, pk, engine=args.engine)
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
    if args.cmd in ("run", "replay"):
        from pathlib import Path
        import json
        from socsim.accounting import InvariantViolation
        from socsim.pack import (ScenarioValidationError, find_pack_path, load_pack,
                                 load_scenario, validate_pack, validate_scenario)
        try:
            sc = load_scenario(Path(args.scenario))
            pk = load_pack(find_pack_path(Path(args.packs_dir), sc.pack))
            validate_pack(pk)
            warns = validate_scenario(sc, pk, engine=args.engine)
        except ScenarioValidationError as e:
            for msg in e.errors:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        except (ValueError, FileNotFoundError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        for w in warns:
            print(f"WARN: {w}")

        if args.cmd == "replay":
            from socsim.replay import (load_observations, run_replay,
                                       validate_observation_set)
            try:
                obs = load_observations(Path(args.observations))
                errs = validate_observation_set(obs, pk)
                if errs:
                    raise ValueError("; ".join(errs))
            except (ValueError, FileNotFoundError) as e:
                print(f"ERROR: {e}", file=sys.stderr)
                return 2
        try:
            if args.cmd == "replay":
                res, replay_result = run_replay(pk, sc, obs, engine=args.engine)
            else:
                if args.engine == "meso":
                    from socsim.meso import run_meso
                    res = run_meso(pk, sc)
                else:
                    from socsim.runner import run_slice
                    res = run_slice(pk, sc)
                replay_result = None
            out = Path(args.out)
            _write_artifacts(res, sc, pk, out,
                             observations_hash=replay_result.observations_hash if replay_result else None)
            if replay_result is not None:
                (out / "replay.json").write_text(
                    json.dumps(replay_result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True),
                    encoding="utf-8")
            from socsim.report.build import build_report
            build_report(res, out, replay=replay_result)
        except InvariantViolation as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 3
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
            return 4
        if replay_result is not None:
            print(f"OK: replay -> {out}  (config_hash={res.meta['config_hash'][:12]}, "
                  f"obs_hash={replay_result.observations_hash[:12]})")
        else:
            print(f"OK: run -> {out}  (config_hash={res.meta['config_hash'][:12]})")
        return 0
    if args.cmd == "proposal":
        from pathlib import Path
        from socsim.pack import find_pack_path, load_pack, validate_pack
        from socsim.proposal import load_proposal, validate_proposal
        try:
            prop = load_proposal(Path(args.file))
            pk = load_pack(find_pack_path(Path(args.packs_dir), prop.pack))
            validate_pack(pk)
            errs = validate_proposal(prop, pk)
        except (ValueError, FileNotFoundError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        if errs:
            for msg in errs:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        print(f"OK: proposal {prop.id}（{prop.kind} -> {prop.target}, pack={pk.meta.name}）")
        return 0
    print("sensitivity: M5 后实现", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
