"""1922 年 M2.8 的 4 个极端角点 200 年探针（schema/宽集合区间端点组合）。

只使用 1922 年起点与一般先验，不读取 1922 年后历史数据；seed=42。
角点组合（target / feedback / TFP 初值 / migration / resource）：
  low_all  = 0.50 / 0.50 / 0.014 / 0.05 / 10000
  high_all = 0.65 / 1.00 / 0.026 / 0.14 / 50000
  low_demand_high_tfp = 0.50 / 0.50 / 0.026 / 0.14 / 10000
  high_share_low_tfp  = 0.65 / 1.00 / 0.014 / 0.05 / 50000
输出 runs/ussr_1922_corner_probe/summary.json；4 个进程并行约 5 分钟。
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
PACK = ROOT / "packs" / "ussr_1922" / "pack.yaml"
OUT = ROOT / "runs" / "ussr_1922_corner_probe" / "summary.json"

CORNERS = {
    "low_all": {
        "labor_share_target": 0.50, "wage_share_feedback": 0.50,
        "tfp_growth_initial_annual": 0.014, "migration_search_rate": 0.05,
        "resource_stock_quarters": 10000.0},
    "high_all": {
        "labor_share_target": 0.65, "wage_share_feedback": 1.0,
        "tfp_growth_initial_annual": 0.026, "migration_search_rate": 0.14,
        "resource_stock_quarters": 50000.0},
    "low_demand_high_tfp": {
        "labor_share_target": 0.50, "wage_share_feedback": 0.50,
        "tfp_growth_initial_annual": 0.026, "migration_search_rate": 0.14,
        "resource_stock_quarters": 10000.0},
    "high_share_low_tfp": {
        "labor_share_target": 0.65, "wage_share_feedback": 1.0,
        "tfp_growth_initial_annual": 0.014, "migration_search_rate": 0.05,
        "resource_stock_quarters": 50000.0},
}


def run_one(job):
    name, upd = job
    base = load_pack(PACK)
    rb = type(base.data.realism).model_validate(
        {**base.data.realism.model_dump(), **upd})
    pk = base.model_copy(update={"data": base.data.model_copy(update={"realism": rb})})
    validate_pack(pk)
    sc = Scenario(name=f"corner-{name}", pack=pk.meta.name, seed=42,
                  horizon=Horizon(start_year=1922, years=200), cards=[])
    validate_scenario(sc, pk, engine="meso")
    t0 = time.time()
    st, ctx = _initial_state_realism(pk, sc)
    rows = []
    peak = None
    max_dd = 0.0
    for t in range(ctx["T"]):
        ns, rec, ch, diag = _quarter_eval_realism(st, ctx, t)
        y = float(diag["Y_val"])
        peak = y if peak is None else max(peak, y)
        max_dd = min(max_dd, y / max(peak, 1e-12) - 1.0)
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
        })
        st = ns
    gates = plausibility_gates(rows)
    Y = np.array([r["Y_total"] for r in rows])
    u = np.array([r["unemployment_rate"] for r in rows])
    ls = np.array([r["labor_share"] for r in rows])
    return name, {
        "params": upd, "elapsed_sec": round(time.time() - t0, 1),
        "Y_final": float(Y[-1]),
        "annual_growth": float((Y[-1] / Y[0]) ** (1.0 / max(len(rows) / 4.0, 1.0)) - 1.0),
        "labor_share_min": float(ls.min()), "labor_share_max": float(ls.max()),
        "unemployment_max": float(u.max()), "unemployment_mean": float(u.mean()),
        "max_debt_ratio_abs": float(max(abs(r["debt_to_gdp"]) for r in rows)),
        "max_household_debt_ratio": float(max(r["household_debt_to_gdp"] for r in rows)),
        "max_household_assets_ratio": float(max(r["household_assets_to_gdp"] for r in rows)),
        "max_excess_demand_gap": float(max(r["excess_demand_gap"] for r in rows)),
        "min_xi_mean": float(min(r["xi_mean"] for r in rows)),
        "resource_min": float(min(r["resource_ratio"] for r in rows)),
        "negative_growth_quarters": int((np.diff(np.log(Y)) < 0).sum()),
        "max_drawdown": float(max_dd),
        "gates_all_pass": bool(gates.get("all_pass")),
        "gates_failed": [k for k, v in gates.items() if k != "all_pass" and not v.get("pass")],
    }


def main():
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = dict(ex.map(run_one, list(CORNERS.items())))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1),
                               "corners": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    failed = [k for k, v in results.items() if not v["gates_all_pass"]]
    if failed:
        raise SystemExit(f"corner probes failed plausibility gates: {failed}")


if __name__ == "__main__":
    main()
