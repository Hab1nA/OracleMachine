"""1922 年 M2.5 的种子化集合推演（60 年 × 8 路径）：周期/不确定性与参数稳健性。

- 只使用 1922 年起点 + 一般先验；不读取任何 1922 年后历史数据。
- 每条路径随机抽样关键 C 级先验（TFP、劳动份额目标、迁移摩擦、资源存量），
  并开启温和的 AR(1) TFP / 投资信心冲击。
- 输出 runs/ussr_1922_ensemble/summary.json：各路径统计、分布带、门禁通过率与回撤。
"""
from __future__ import annotations
from pathlib import Path
import json
import time
import numpy as np

from socsim.pack import load_pack, validate_pack, validate_scenario
from socsim.schema import Scenario, Horizon
from socsim.realism import (_initial_state_realism, _quarter_eval_realism,
                           plausibility_gates)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ussr_1922_ensemble"


def run_path(base_pack, rb, seed: int, years: int = 60) -> dict:
    pk = base_pack.model_copy(update={"data": base_pack.data.model_copy(update={"realism": rb})})
    validate_pack(pk)
    sc = Scenario(
        name=f"ensemble-{seed}", pack=pk.meta.name, seed=seed,
        horizon=Horizon(start_year=1922, years=years), cards=[])
    validate_scenario(sc, pk, engine="meso")
    st, ctx = _initial_state_realism(pk, sc)
    rows = []
    peaks = []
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
        "resource_min": float(min(r["resource_ratio"] for r in rows)),
        "peasant_min": float(min(r["P_peasant"] for r in rows)),
        "negative_growth_quarters": int(np.sum(dq < 0.0)),
        "worst_quarter_growth": float(dq.min()) if len(dq) else None,
        "max_drawdown": float(max_dd),
        "gates_all_pass": bool(gates.get("all_pass")),
        "gates_failed": [k for k, v in gates.items()
                         if k != "all_pass" and not v.get("pass", False)],
    }


def main() -> None:
    base = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    base_rb = base.data.realism
    seeds = [42, 43, 44, 45, 46, 47, 48, 49]
    results = []
    t0 = time.time()
    for k, seed in enumerate(seeds):
        rng = np.random.default_rng(seed * 7919 + 12345)
        rb = base_rb.model_copy(update={
            "tfp_shock_sigma_annual": 0.02,
            "tfp_shock_persistence": 0.80,
            "investment_shock_sigma_annual": 0.04,
            "investment_shock_persistence": 0.65,
            "labor_share_target": float(rng.uniform(0.50, 0.58)),
            "tfp_growth_initial_annual": float(rng.uniform(0.016, 0.024)),
            "migration_search_rate": float(rng.uniform(0.06, 0.12)),
            "wage_share_feedback": float(rng.uniform(0.6, 1.0)),
            "resource_stock_quarters": float(rng.uniform(15000.0, 45000.0)),
        })
        r = run_path(base, rb, seed, years=60)
        r["sampled_params"] = {
            "labor_share_target": rb.labor_share_target,
            "tfp_growth_initial_annual": rb.tfp_growth_initial_annual,
            "migration_search_rate": rb.migration_search_rate,
            "wage_share_feedback": rb.wage_share_feedback,
            "resource_stock_quarters": rb.resource_stock_quarters,
        }
        results.append(r)
        print(k + 1, "/", len(seeds), seed, r["annual_growth"], r["unemployment_max"],
              r["gates_all_pass"], flush=True)

    def dist(key):
        vals = np.array([r[key] for r in results], float)
        return {"min": float(vals.min()), "p10": float(np.percentile(vals, 10)),
                "median": float(np.median(vals)), "p90": float(np.percentile(vals, 90)),
                "max": float(vals.max())}

    summary = {
        "note": ("60-year seeded ensemble (8 paths); 1922 start + general priors only; "
                 "not fitted to post-1922 history and not a statistical confidence interval"),
        "elapsed_sec": round(time.time() - t0, 1),
        "paths": results,
        "distribution": {
            k: dist(k) for k in
            ("annual_growth", "labor_share_min", "labor_share_max", "unemployment_max",
             "max_debt_ratio_abs", "max_drawdown", "negative_growth_quarters", "resource_min")
        },
        "gates_pass_rate": float(np.mean([r["gates_all_pass"] for r in results])),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary["distribution"], ensure_ascii=False, indent=2))
    print("gate pass rate", summary["gates_pass_rate"])
    if summary["gates_pass_rate"] < 1.0:
        failed = [r["seed"] for r in results if not r["gates_all_pass"]]
        raise SystemExit(f"ensemble paths failed plausibility gates: {failed}")


if __name__ == "__main__":
    main()
