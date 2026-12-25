"""M2.8 政策卡 40 年烟雾测试（4 类卡；不读取任何 1922 年后历史数据）。

每类卡从 1922 年起运行 40 年（160 季），检查门禁与不变量；输出 summary.json。
注意：这是机制接线/稳定性烟雾测试，不是对现实政策效果的预测。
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
from socsim.realism import _initial_state_realism, _quarter_eval_realism, plausibility_gates
from socsim.schema import Horizon, Scenario

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ussr_1922_policy_cards_40y" / "summary.json"
CARDS = {
    "income_tax_x1.1": {"type": "policy.income_tax", "multiplier": 1.1, "start_year": 1922},
    "gov_spending_plus2pp": {"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 1922},
    "consumption_tax_plus5pp": {"type": "policy.consumption_tax", "delta_rate": 0.05, "start_year": 1922},
    "minimum_wage_growth_2pct": {"type": "policy.minimum_wage", "annual_growth": 0.02, "start_year": 1922},
}


def _run_card(job):
    name, years = job
    pk = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    validate_pack(pk)
    sc = Scenario(name=f"smoke-{name}", pack=pk.meta.name, seed=42,
                  horizon=Horizon(start_year=1922, years=years), cards=[CARDS[name]])
    validate_scenario(sc, pk, engine="meso")
    st, ctx = _initial_state_realism(pk, sc)
    rows = []
    for t in range(ctx["T"]):
        st, rec, ch, diag = _quarter_eval_realism(st, ctx, t)
        rows.append({
            "year": 1922 + t // 4,
            "Y_total": float(diag["Y_val"]),
            "unemployment_rate": float(rec["unemployment_rate"][0]),
            "labor_share": float(rec["labor_share"][0]),
            "deficit_to_gdp": float(rec["deficit_to_gdp"][0]),
            "debt_to_gdp": float(rec["debt_to_gdp"][0]),
            "household_debt_to_gdp": float(rec["household_debt_to_gdp"][0]),
            "resource_ratio": float(st.R_stock / max(ctx["R0"], 1e-12)),
        })
    g = plausibility_gates(rows)
    Y = np.array([r["Y_total"] for r in rows])
    ls = np.array([r["labor_share"] for r in rows])
    u = np.array([r["unemployment_rate"] for r in rows])
    return name, {
        "card": CARDS[name], "years": years,
        "Y_final": float(Y[-1]),
        "annual_growth": float((Y[-1] / Y[0]) ** (1.0 / (len(rows) / 4.0)) - 1.0),
        "labor_share_min": float(ls.min()), "labor_share_max": float(ls.max()),
        "unemployment_max": float(u.max()),
        "max_debt_ratio_abs": float(max(abs(r["debt_to_gdp"]) for r in rows)),
        "household_debt_ratio_max": float(max(r["household_debt_to_gdp"] for r in rows)),
        "resource_min": float(min(r["resource_ratio"] for r in rows)),
        "gates_all_pass": bool(g.get("all_pass")),
        "gates_failed": [k for k, v in g.items() if k != "all_pass" and not v.get("pass", False)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    jobs = [(name, args.years) for name in CARDS]
    t0 = time.time()
    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as ex:
            pairs = list(ex.map(_run_card, jobs))
    else:
        pairs = [_run_card(j) for j in jobs]
    results = dict(pairs)
    out = {"note": f"{args.years}-year policy-card smoke test on 1922 environment; not a historical forecast",
           "elapsed_sec": round(time.time() - t0, 1), "variants": results}
    p = Path(args.out)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in results.items():
        print(k, "pass", v["gates_all_pass"], "Yf", round(v["Y_final"], 1),
              "g", round(v["annual_growth"] * 100, 2), "u", round(v["unemployment_max"] * 100, 2),
              "failed", v["gates_failed"], flush=True)
    failed = [k for k, v in results.items() if not v["gates_all_pass"]]
    if failed:
        raise SystemExit(f"policy-card smoke failed gates: {failed}")


if __name__ == "__main__":
    main()
