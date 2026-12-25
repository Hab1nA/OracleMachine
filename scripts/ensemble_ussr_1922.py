"""1922 年 M2.8 的种子化集合推演（默认 60 年 × 8 路径）：周期/不确定性与参数稳健性。

- 只使用 1922 年起点 + 一般先验；不读取任何 1922 年后历史数据。
- 每条路径随机抽样关键 C 级先验（TFP、劳动份额目标、迁移摩擦、资源存量），
  并开启温和的 AR(1) TFP / 投资信心冲击。
- 输出 runs/ussr_1922_ensemble/summary.json：各路径统计、分布带、门禁通过率与回撤。

可用参数（用于可复核的扩展集合，例如 32 种子/宽范围）：
  --seeds 42-73 --years 60 --jobs 16 --out-dir runs/ussr_1922_ensemble_32
  --seeds 100-131 --target-range 0.50,0.65 --feedback-range 0.5,1.0 \
    --migration-range 0.05,0.14 --tfp-range 0.014,0.026 --resource-range 10000,50000
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import os
import time

# 固定单线程 BLAS/OpenMP 归约顺序，保证跨环境与归档逐位一致（config_hash 不含线程数）
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

from socsim.pack import load_pack, validate_pack, validate_scenario
from socsim.schema import Scenario, Horizon
from socsim.realism import (_initial_state_realism, _quarter_eval_realism,
                           plausibility_gates)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ussr_1922_ensemble"
DEFAULT_RANGES = {
    "labor_share_target": (0.50, 0.58),
    "tfp_growth_initial_annual": (0.016, 0.024),
    "migration_search_rate": (0.06, 0.12),
    "wage_share_feedback": (0.6, 1.0),
    "resource_stock_quarters": (15000.0, 45000.0),
}


def run_path(base_pack, rb, seed: int, years: int = 60) -> dict:
    pk = base_pack.model_copy(update={"data": base_pack.data.model_copy(update={"realism": rb})})
    validate_pack(pk)
    sc = Scenario(
        name=f"ensemble-{seed}", pack=pk.meta.name, seed=seed,
        horizon=Horizon(start_year=1922, years=years), cards=[])
    validate_scenario(sc, pk, engine="meso")
    st, ctx = _initial_state_realism(pk, sc)
    rows = []
    peak = None
    max_dd = 0.0
    for t in range(ctx["T"]):
        ns, rec, ch, diag = _quarter_eval_realism(st, ctx, t)
        y = float(diag["Y_val"])
        peak = y if peak is None else max(peak, y)
        dd = y / max(peak, 1e-12) - 1.0
        max_dd = min(max_dd, dd)
        rows.append({
            "year": 1922 + t // 4,
            "Y_total": y,
            "unemployment_rate": float(rec["unemployment_rate"][0]),
            "labor_share": float(rec["labor_share"][0]),
            "deficit_to_gdp": float(rec["deficit_to_gdp"][0]),
            "debt_to_gdp": float(ns.B / max(ns.Y_total_prev_val, 1e-12)),
            "household_debt_to_gdp": float(rec["household_debt_to_gdp"][0]),
            "household_assets_to_gdp": float(rec["household_assets_to_gdp"][0]),
            "excess_demand_gap": float(rec["excess_demand_gap"][0]),
            "xi_mean": float(np.mean(rec["xi_total"])),
            "resource_ratio": float(ns.R_stock / max(ctx["R0"], 1e-12)),
            "P_peasant": float(rec["P"][0]),
        })
        st = ns
    gates = plausibility_gates(rows)
    Y = np.array([r["Y_total"] for r in rows])
    u = np.array([r["unemployment_rate"] for r in rows])
    ls = np.array([r["labor_share"] for r in rows])
    dq = np.diff(np.log(Y))
    years_eff = max(len(rows) / 4.0, 1.0)
    return {
        "seed": seed,
        "Y_initial": float(Y[0]), "Y_final": float(Y[-1]),
        "annual_growth": float((Y[-1] / Y[0]) ** (1.0 / years_eff) - 1.0),
        "labor_share_min": float(ls.min()), "labor_share_max": float(ls.max()),
        "labor_share_mean": float(ls.mean()),
        "unemployment_max": float(u.max()), "unemployment_mean": float(u.mean()),
        "max_debt_ratio_abs": float(max(abs(r["debt_to_gdp"]) for r in rows)),
        "max_deficit_abs": float(max(abs(r["deficit_to_gdp"]) for r in rows)),
        "max_household_debt_ratio": float(max(r["household_debt_to_gdp"] for r in rows)),
        "max_household_assets_ratio": float(max(r["household_assets_to_gdp"] for r in rows)),
        "max_excess_demand_gap": float(max(r["excess_demand_gap"] for r in rows)),
        "min_xi_mean": float(min(r["xi_mean"] for r in rows)),
        "resource_min": float(min(r["resource_ratio"] for r in rows)),
        "peasant_min": float(min(r["P_peasant"] for r in rows)),
        "negative_growth_quarters": int(np.sum(dq < 0.0)),
        "worst_quarter_growth": float(dq.min()) if len(dq) else None,
        "max_drawdown": float(max_dd),
        "gates_all_pass": bool(gates.get("all_pass")),
        "gates_failed": [k for k, v in gates.items()
                         if k != "all_pass" and not v.get("pass", False)],
    }


def _sample_rb(base_rb, seed: int, ranges: dict, years: int):
    rng = np.random.default_rng(seed * 7919 + 12345)
    upd = {
        "tfp_shock_sigma_annual": 0.02,
        "tfp_shock_persistence": 0.80,
        "investment_shock_sigma_annual": 0.04,
        "investment_shock_persistence": 0.65,
    }
    for k, (lo, hi) in ranges.items():
        upd[k] = float(rng.uniform(lo, hi))
    # 用 model_validate 而非 model_copy(update=...)：后者跳过 pydantic 约束（如
    # labor_share_target 的 [0.50, 0.65]），会让 CLI --target-range 绕过 schema 下界。
    return type(base_rb).model_validate({**base_rb.model_dump(), **upd})


def _run_seed(job):
    seed, years, ranges = job
    base = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    rb = _sample_rb(base.data.realism, seed, ranges, years)
    try:
        r = run_path(base, rb, seed, years=years)
    except Exception as e:  # noqa: BLE001
        # InvariantViolation 在 Windows ProcessPool 下不可 pickle；在 worker 内转成字符串返回。
        return {"seed": seed, "error": f"{type(e).__name__}: {str(e)[:1200]}"}
    r["sampled_params"] = {
        "labor_share_target": rb.labor_share_target,
        "tfp_growth_initial_annual": rb.tfp_growth_initial_annual,
        "migration_search_rate": rb.migration_search_rate,
        "wage_share_feedback": rb.wage_share_feedback,
        "resource_stock_quarters": rb.resource_stock_quarters,
    }
    return r


def _parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _parse_range(text: str) -> tuple[float, float]:
    a, b = text.split(",", 1)
    return float(a), float(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42-49", help="如 42-49 或 42,43,45")
    ap.add_argument("--years", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=1, help="并行进程数（默认 1 串行）")
    ap.add_argument("--out-dir", default="runs/ussr_1922_ensemble")
    ap.add_argument("--target-range", default="0.50,0.58")
    ap.add_argument("--tfp-range", default="0.016,0.024")
    ap.add_argument("--migration-range", default="0.06,0.12")
    ap.add_argument("--feedback-range", default="0.6,1.0")
    ap.add_argument("--resource-range", default="15000,45000")
    args = ap.parse_args()
    seeds = _parse_seeds(args.seeds)
    ranges = dict(DEFAULT_RANGES)
    ranges["labor_share_target"] = _parse_range(args.target_range)
    ranges["tfp_growth_initial_annual"] = _parse_range(args.tfp_range)
    ranges["migration_search_rate"] = _parse_range(args.migration_range)
    ranges["wage_share_feedback"] = _parse_range(args.feedback_range)
    ranges["resource_stock_quarters"] = _parse_range(args.resource_range)
    # 显式校验 CLI 范围边界符合 PackRealism schema（避免 model_copy 绕过约束）
    base_rb = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml").data.realism
    for k, (lo, hi) in ranges.items():
        if lo > hi:
            raise SystemExit(f"empty range for {k}: [{lo}, {hi}]")
        for v in (lo, hi):
            try:
                type(base_rb).model_validate({**base_rb.model_dump(), k: float(v)})
            except Exception as e:  # pydantic.ValidationError
                raise SystemExit(f"range {k}=[{lo}, {hi}] violates PackRealism schema: {e}")
    t0 = time.time()
    jobs = [(s, args.years, ranges) for s in seeds]
    if args.jobs and args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=int(args.jobs)) as ex:
            results = list(ex.map(_run_seed, jobs))
    else:
        results = [_run_seed(j) for j in jobs]
    errors = [(r["seed"], r["error"]) for r in results if "error" in r]
    if errors:
        raise SystemExit(f"ensemble seeds failed: {errors}")
    results.sort(key=lambda r: r["seed"])
    for k, r in enumerate(results):
        print(k + 1, "/", len(results), r["seed"], r["annual_growth"], r["unemployment_max"],
              r["gates_all_pass"], flush=True)

    def dist(key):
        vals = np.array([r[key] for r in results], float)
        return {"min": float(vals.min()), "p10": float(np.percentile(vals, 10)),
                "median": float(np.median(vals)), "p90": float(np.percentile(vals, 90)),
                "max": float(vals.max())}

    summary = {
        "note": (f"{args.years}-year seeded ensemble ({len(results)} paths); 1922 start + general priors only; "
                 "not fitted to post-1922 history and not a statistical confidence interval"),
        "seeds": seeds, "years": args.years, "ranges": {k: list(v) for k, v in ranges.items()},
        "elapsed_sec": round(time.time() - t0, 1),
        "paths": results,
        "distribution": {
            k: dist(k) for k in
            ("annual_growth", "labor_share_min", "labor_share_max", "unemployment_max",
             "max_debt_ratio_abs", "max_drawdown", "negative_growth_quarters", "resource_min")
        },
        "gates_pass_rate": float(np.mean([r["gates_all_pass"] for r in results])),
    }
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps(summary["distribution"], ensure_ascii=False, indent=2))
    print("gate pass rate", summary["gates_pass_rate"])
    if summary["gates_pass_rate"] < 1.0:
        failed = [r["seed"] for r in results if not r["gates_all_pass"]]
        raise SystemExit(f"ensemble paths failed plausibility gates: {failed}")


if __name__ == "__main__":
    main()
