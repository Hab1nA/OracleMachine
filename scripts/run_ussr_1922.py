"""独立推演 1922 年苏联建国环境：不含任何后续历史事件/政策卡，最长 200 年。

停止条件（满足任一即停）：
1. 模型内部崩溃：InvariantViolation（会计/供需/边界不变量失败）；
2. 系统性崩溃：失业率 >= 90% 或实际 GDP < 初始 10%，连续 4 个季度；
3. 稳态收敛：核心比率（失业率、劳动份额、资本收入份额、赤字率）连续 40 个季度波动 <1e-5；
4. 到达第 200 年（800 季度）上限。
"""
from __future__ import annotations
from pathlib import Path
import csv
import json
import time
import numpy as np

from socsim.accounting import InvariantViolation
from socsim.meso import _initial_state, _quarter_eval
from socsim.pack import load_pack
from socsim.schema import Horizon, Scenario

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ussr_1922_200y"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-years", type=int, default=200)
    ap.add_argument("--progress-every", type=int, default=20)
    args = ap.parse_args()
    pk = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    scenario = Scenario.model_construct(
        name="ussr_1922 independent long run", pack=pk.meta.name, seed=42,
        horizon=Horizon.model_construct(start_year=1922, years=args.max_years), cards=[])
    state, ctx = _initial_state(pk, scenario)
    T = ctx["T"]
    OUT.mkdir(parents=True, exist_ok=True)
    progress_path = OUT / "progress.log"
    progress_path.write_text("", encoding="utf-8")
    controls = {"tax_mult": 1.0, "cons_add": 0.0, "cut": 1.0}

    rows = []
    stop_reason = "year_limit"
    stop_year = 1922 + args.max_years - 1
    stop_quarter = T - 1
    crash_count = 0
    below_gdp_count = 0
    ratio_history = []
    t0 = time.time()

    def _y_real(rec):
        return float(np.dot(rec["p"], rec["Y"]))

    Y0_real = None
    for t in range(T):
        year = 1922 + t // 4
        try:
            ns, rec, ch, diag = _quarter_eval(state, ctx, t, controls, frozenset())
        except InvariantViolation as e:
            stop_reason = f"invariant_violation: {e}"
            stop_year = year
            stop_quarter = t
            break
        except Exception as e:
            stop_reason = f"runtime_breakdown: {type(e).__name__}: {e}"
            stop_year = year
            stop_quarter = t
            break
        prev_state = state
        state = ns
        y_real = _y_real(rec)
        if not np.isfinite(y_real) or y_real <= 0.0:
            stop_reason = f"numerical_divergence: y_real={y_real}"
            stop_year = year
            stop_quarter = t
            rows.append({
                "quarter": t, "year": year, "q": t % 4, "y_real": float(y_real),
                "y_qty": float(np.sum(rec["Y"])), "y_yd": float(np.sum(rec["Yd"])),
                "y_act": float(np.sum(rec["Yact"])), "u_cap": float(rec["u"][0]),
                "unemployment_rate": float(rec["unemployment_rate"][0]),
                "labor_share": float(rec["labor_share"][0]),
                "capital_share": float(rec["capital_share"][0]),
                "deficit_to_gdp": float(rec["deficit_to_gdp"][0]),
                "p_mean": float(np.mean(rec["p"])),
                "p_min": float(np.min(rec["p"])), "p_max": float(np.max(rec["p"])),
                "H": float(rec["H"][0]), "L_total": float(np.sum(prev_state.L)),
                "Pop": float(prev_state.Pop), "B": float(prev_state.B),
            })
            break
        if Y0_real is None:
            Y0_real = y_real
        unemp = float(rec["unemployment_rate"][0])
        row = {
            "quarter": t, "year": year, "q": t % 4,
            "y_real": y_real, "y_qty": float(np.sum(rec["Y"])),
            "y_yd": float(np.sum(rec["Yd"])), "y_act": float(np.sum(rec["Yact"])),
            "u_cap": float(rec["u"][0]),
            "unemployment_rate": unemp,
            "labor_share": float(rec["labor_share"][0]),
            "capital_share": float(rec["capital_share"][0]),
            "deficit_to_gdp": float(rec["deficit_to_gdp"][0]),
            "p_mean": float(np.mean(rec["p"])),
            "p_min": float(np.min(rec["p"])), "p_max": float(np.max(rec["p"])),
            "H": float(rec["H"][0]), "L_total": float(np.sum(prev_state.L)),
            "Pop": float(prev_state.Pop), "B": float(prev_state.B),
        }
        rows.append(row)
        ratio_history.append((unemp, row["labor_share"], row["capital_share"], row["deficit_to_gdp"]))
        if t % max(1, args.progress_every) == 0 or t == T - 1:
            line = (f"t={t} year={year} Y={y_real:.2f} unemp={unemp:.3f} "
                    f"lab={row['labor_share']:.3f} def={row['deficit_to_gdp']:.3f} "
                    f"p=[{row['p_min']:.3f},{row['p_max']:.3f}] dt={time.time()-t0:.1f}s")
            print(line, flush=True)
            with progress_path.open("a", encoding="utf-8") as pf:
                pf.write(line + "\n")

        # 崩溃判据（连续 4 季）
        crash_count = crash_count + 1 if unemp >= 0.90 else 0
        below_gdp_count = below_gdp_count + 1 if y_real < 0.10 * Y0_real else 0
        if crash_count >= 4:
            stop_reason = "systemic_collapse: unemployment>=90% for 4 quarters"
            stop_year, stop_quarter = year, t
            break
        if below_gdp_count >= 4:
            stop_reason = "systemic_collapse: real GDP<10% of initial for 4 quarters"
            stop_year, stop_quarter = year, t
            break
        # 稳态判据（连续 40 季核心比率极差 <1e-5）
        if len(ratio_history) >= 40:
            arr = np.asarray(ratio_history[-40:], float)
            rng = np.max(np.abs(arr - arr.mean(axis=0)) / np.maximum(1.0, np.abs(arr.mean(axis=0))), axis=0)
            if np.max(rng) < 1e-5 and t >= 80:
                stop_reason = "steady_state: core ratios stable for 40 quarters"
                stop_year, stop_quarter = year, t
                break

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "socsim M2 (run_meso core, independent deduction)",
        "pack": "ussr_1922", "initial_year": 1922, "max_years": args.max_years,
        "stop_reason": stop_reason, "stop_year": stop_year, "stop_quarter": stop_quarter,
        "quarters_run": len(rows), "elapsed_sec": round(time.time() - t0, 1),
        "initial": rows[0] if rows else None,
        "final": rows[-1] if rows else None,
        "min_y_real": min((r["y_real"] for r in rows), default=None),
        "max_unemployment": max((r["unemployment_rate"] for r in rows), default=None),
        "max_deficit_to_gdp": max((r["deficit_to_gdp"] for r in rows), default=None),
        "min_labor_share": min((r["labor_share"] for r in rows), default=None),
        "max_labor_share": max((r["labor_share"] for r in rows), default=None),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    (OUT / "trajectory.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    with (OUT / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    # 每年一条年度摘要
    print("\nyear  y_real  unemp  labor_share deficit/GDP")
    seen_year = None
    for r in rows:
        if r["q"] == 0 or seen_year != r["year"]:
            print(f"{r['year']}  {r['y_real']:.1f}  {r['unemployment_rate']:.3f}  "
                  f"{r['labor_share']:.3f}  {r['deficit_to_gdp']:.3f}")
            seen_year = r["year"]


if __name__ == "__main__":
    main()
