"""对 1922 年 M2.8 独立推演做一组结构性/参数敏感性检查（40 年，不读取 1922 后历史）。

输出 runs/ussr_1922_sensitivity/summary.json：
- 每个变体：40 年窗口的真实产出增长、劳动份额区间、失业率峰值、债务/GDP 峰值、门禁通过情况。
这不是统计置信区间，只是对关键 C 级先验（TFP 衰减、劳动份额目标、迁移摩擦、资源约束、
工资—失业敏感度）的方向性稳健性检查。支持 --jobs N 并行进程（如 --years 200 --jobs 8）。
"""
from __future__ import annotations
from pathlib import Path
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
OUT = ROOT / "runs" / "ussr_1922_sensitivity"


def run_variant(pk, years=40):
    validate_pack(pk)
    sc = Scenario(
        name="sensitivity", pack=pk.meta.name, seed=42,
        horizon=Horizon(start_year=1922, years=years), cards=[])
    validate_scenario(sc, pk, engine="meso")
    st, ctx = _initial_state_realism(pk, sc)
    rows = []
    for t in range(ctx["T"]):
        ns, rec, ch, diag = _quarter_eval_realism(st, ctx, t)
        rows.append({
            "year": 1922 + t // 4,
            "Y_total": float(diag["Y_val"]),
            "unemployment_rate": float(rec["unemployment_rate"][0]),
            "labor_share": float(rec["labor_share"][0]),
            "deficit_to_gdp": float(rec["deficit_to_gdp"][0]),
            "debt_to_gdp": float(rec["debt_to_gdp"][0]),
            "household_debt_to_gdp": float(rec["household_debt_to_gdp"][0]),
            "household_assets_to_gdp": float(rec["household_assets_to_gdp"][0]),
            "excess_demand_gap": float(rec["excess_demand_gap"][0]),
            "xi_mean": float(np.mean(rec["xi_total"])),
            "resource_ratio": float(ns.R_stock / max(ctx["R0"], 1e-12)),
        })
        st = ns
    g = plausibility_gates(rows)
    years_eff = max(len(rows) / 4.0, 1.0)
    out = {
        "years": years,
        "Y_total_initial": rows[0]["Y_total"],
        "Y_total_final": rows[-1]["Y_total"],
        "annual_growth": (rows[-1]["Y_total"] / rows[0]["Y_total"]) ** (1.0 / years_eff) - 1.0,
        "labor_share_min": min(r["labor_share"] for r in rows),
        "labor_share_max": max(r["labor_share"] for r in rows),
        "unemployment_max": max(r["unemployment_rate"] for r in rows),
        "debt_ratio_min": min(r["debt_to_gdp"] for r in rows),
        "debt_ratio_max": max(r["debt_to_gdp"] for r in rows),
        "household_debt_ratio_max": max(r["household_debt_to_gdp"] for r in rows),
        "household_assets_ratio_max": max(r["household_assets_to_gdp"] for r in rows),
        "max_excess_demand_gap": max(r["excess_demand_gap"] for r in rows),
        "min_xi_mean": min(r["xi_mean"] for r in rows),
        "resource_min": min(r["resource_ratio"] for r in rows),
        "gates_all_pass": g.get("all_pass"),
    }
    return out


def _variant_updates(rb):
    """返回各变体的参数覆盖字典（写入 summary 的 variant_params 以便归档自解释）。"""
    return {
        "baseline": {},
        "tfp_low": {
            "tfp_growth_initial_annual": rb.tfp_growth_initial_annual * 0.75,
            "tfp_growth_floor_annual": rb.tfp_growth_floor_annual * 0.75},
        "tfp_high": {
            "tfp_growth_initial_annual": rb.tfp_growth_initial_annual * 1.25,
            "tfp_growth_floor_annual": rb.tfp_growth_floor_annual * 1.25},
        "labor_share_high": {"labor_share_target": 0.60},
        "labor_share_low": {"labor_share_target": 0.50},
        "migration_slow": {"migration_search_rate": 0.05},
        "resource_stress": {"resource_stock_quarters": 10000.0},
        "wage_unemployment_more_sensitive": {"wage_beta_u": 0.20},
        # M2.8 新参数的稳健性变体（不进入默认 8 变体；用 --variants 显式运行）
        "saving_target_low": {"household_saving_rate_target": 0.02},
        "saving_target_high": {"household_saving_rate_target": 0.06},
        "saving_transition_slow": {"household_saving_rate_transition_years": 20.0},
        "wealth_draw_none": {"household_wealth_consumption_rate_annual": 0.0},
        "asset_interest_none": {"household_asset_interest_share": 0.0},
        "erosion_on": {"household_asset_erosion_coef": 0.04},
    }


def _variant_rb(rb, name: str):
    updates = _variant_updates(rb)
    if name not in updates:
        raise KeyError(name)
    upd = updates[name]
    return rb if not upd else rb.model_copy(update=upd)


def _run_variant_job(job):
    name, years = job
    base = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    rb_v = _variant_rb(base.data.realism, name)
    pk = base.model_copy(update={"data": base.data.model_copy(update={"realism": rb_v})})
    t1 = time.time()
    try:
        r = run_variant(pk, years=years)
    except Exception as e:  # noqa: BLE001
        # InvariantViolation 在 Windows ProcessPool 下不可 pickle；转成字符串返回。
        return name, {"error": f"{type(e).__name__}: {str(e)[:1200]}"}
    r["elapsed_sec"] = round(time.time() - t1, 1)
    return name, r


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=40)
    ap.add_argument("--variants", default="",
                    help="逗号分隔的变体名（默认全部；可用 baseline,tfp_low,...）")
    ap.add_argument("--jobs", type=int, default=1, help="并行进程数（默认 1 串行）")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    years = int(args.years)
    out_dir = ROOT / args.out_dir if args.out_dir else OUT
    base = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    names = ["baseline", "tfp_low", "tfp_high", "labor_share_high", "labor_share_low",
             "migration_slow", "resource_stress", "wage_unemployment_more_sensitive"]
    all_variants = names + ["saving_target_low", "saving_target_high", "saving_transition_slow",
                            "wealth_draw_none", "asset_interest_none", "erosion_on"]
    if args.variants:
        wanted = [x.strip() for x in args.variants.split(",") if x.strip()]
        unknown = [x for x in wanted if x not in all_variants]
        if unknown:
            raise SystemExit(f"unknown variants: {unknown}")
        names = wanted
    results = {}
    t0 = time.time()
    jobs = [(name, years) for name in names]
    if args.jobs and args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=int(args.jobs)) as ex:
            pairs = list(ex.map(_run_variant_job, jobs))
    else:
        pairs = [_run_variant_job(j) for j in jobs]
    for name, r in pairs:
        results[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    errors = [(k, v["error"]) for k, v in results.items() if "error" in v]
    if errors:
        raise SystemExit(f"sensitivity variants failed with exceptions: {errors}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ups = _variant_updates(base.data.realism)
    (out_dir / "summary.json").write_text(json.dumps({
        "note": f"{years}-year directional sensitivity; not a confidence interval and not fitted to post-1922 history",
        "elapsed_sec": round(time.time() - t0, 1),
        "variant_params": {name: ups[name] for name in names},
        "variants": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_dir / "summary.json")
    failed = [k for k, v in results.items() if not v.get("gates_all_pass")]
    if failed:
        raise SystemExit(f"sensitivity variants failed plausibility gates: {failed}")


if __name__ == "__main__":
    main()
