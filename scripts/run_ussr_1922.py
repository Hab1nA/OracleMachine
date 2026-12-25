"""独立推演 1922 年苏联建国环境（M2.8 现实主义层）：不含任何后续历史事件/政策卡，最长 200 年。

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
import os
import time

# 固定单线程 BLAS/OpenMP 归约顺序，保证跨环境与归档逐位一致（config_hash 不含线程数）
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

from socsim.accounting import InvariantViolation
from socsim.pack import load_pack, validate_pack, validate_scenario
from socsim.realism import (_initial_state_realism, _quarter_eval_realism,
                           plausibility_gates)
from socsim.schema import Horizon, Scenario
from socsim.runner import config_hash, resolved_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ussr_1922_200y_realism"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-years", type=int, default=200)
    ap.add_argument("--progress-every", type=int, default=20)
    args = ap.parse_args()
    pk = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    validate_pack(pk)
    scenario = Scenario(
        name="ussr_1922 independent long run (M2.8 realism)", pack=pk.meta.name, seed=42,
        horizon=Horizon(start_year=1922, years=args.max_years), cards=[])
    validate_scenario(scenario, pk, engine="meso")
    state, ctx = _initial_state_realism(pk, scenario)
    T = ctx["T"]
    E0 = float(state.L.sum())
    initial_state = {
        "Y_total": float(ctx["total_Y0"]), "E_formal": E0,
        "P_peasant": float(state.P), "U": float(state.U), "NLF": float(state.NLF),
        "Pop": float(state.Pop),
        "unemployment_rate": float(state.U / max(E0 + state.U, 1e-12)),
        "labor_share": float(ctx["base_labor_share"]),
        "debt_to_gdp": float(state.B / max(ctx["total_Y0"], 1e-12)),
        "household_debt": float(state.household_debt),
        "household_assets": float(state.household_assets),
        "resource_ratio": 1.0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    progress_path = OUT / "progress.log"
    progress_path.write_text("", encoding="utf-8")

    rows = []
    stop_reason = "year_limit"
    stop_year = 1922 + args.max_years - 1
    stop_quarter = T - 1
    crash_count = 0
    below_gdp_count = 0
    ratio_history = []
    t0 = time.time()
    Y0_total = None

    for t in range(T):
        year = 1922 + t // 4
        try:
            ns, rec, ch, diag = _quarter_eval_realism(state, ctx, t)
        except InvariantViolation as e:
            stop_reason = f"invariant_violation: {e}"
            stop_year, stop_quarter = year, t
            break
        except Exception as e:  # noqa: BLE001
            stop_reason = f"runtime_breakdown: {type(e).__name__}: {e}"
            stop_year, stop_quarter = year, t
            break
        prev = state
        state = ns
        y = float(diag["Y_val"])
        if not np.isfinite(y) or y <= 0.0:
            stop_reason = f"numerical_divergence: Y_total={y}"
            stop_year, stop_quarter = year, t
            break
        if Y0_total is None:
            Y0_total = y
        W_total = float(np.sum(rec["W"]))
        Yp = float(rec["Y_peasant"][0])
        Yf = float(rec["Y_f_val"][0]) if np.ndim(rec["Y_f_val"]) else float(rec["Y_f_val"])
        # 结构转型份额：农业含小农产出；工业=采矿+金属+轻工+建筑；其余为服务/其他
        Y_ind_total = rec["Y"].copy()
        Y_ind_total[0] += Yp
        tot_ind = max(float(Y_ind_total.sum()), 1e-12)
        agri_share = float(Y_ind_total[0] / tot_ind)
        industry_share = float(Y_ind_total[[1, 2, 3, 4]].sum() / tot_ind)
        services_share = max(0.0, 1.0 - agri_share - industry_share)
        C_val = float(np.sum(rec["Cr"]))
        C_own = float(rec["C_own"][0])
        G_val = float(np.sum(rec["Gr"]))
        I_val = float(np.sum(rec["I_real"]))
        pop = float(rec["Pop"][0])
        row = {
            "quarter": t, "year": year, "q": t % 4,
            "Y_total": y, "Y_formal": Yf, "Y_peasant": Yp,
            "gdp_per_16plus_annual": 4.0 * y * 1e4 / max(pop, 1e-12),
            "unemployment_rate": float(rec["unemployment_rate"][0]),
            "labor_share": float(rec["labor_share"][0]),
            "capital_share": float(rec["capital_share"][0]),
            "total_labor_mixed_share": (W_total + Yp) / max(y, 1e-12),
            "deficit_to_gdp": float(rec["deficit_to_gdp"][0]),
            "debt_to_gdp": float(rec["debt_to_gdp"][0]),
            "household_debt": float(rec["household_debt"][0]),
            "household_debt_to_gdp": float(rec["household_debt_to_gdp"][0]),
            "household_assets": float(rec["household_assets"][0]),
            "household_assets_to_gdp": float(rec["household_assets_to_gdp"][0]),
            "household_net_worth": float(rec["household_assets"][0] - rec["household_debt"][0]),
            "interest_a_total": float(rec["interest_a_total"][0]),
            "erosion_h_total": float(rec["erosion_h_total"][0]),
            "S_h_total": float(rec["S_h_total"][0]),
            "Ydisp_total": float(np.sum(rec["Ydisp"])),
            "P_peasant": float(rec["P"][0]), "E_formal": float(rec["E_formal"][0]),
            "U": float(rec["U"][0]), "NLF": float(rec["NLF"][0]), "Pop": pop,
            "peasant_share": float(rec["peasant_share"][0]),
            "w_avg": float(rec["w_bar"][0]), "prod": float(rec["prod"][0]),
            "K": float(np.sum(rec["K_end"])), "KA": float(np.sum(rec["KA_end"])),
            "resource_ratio": float(ns.R_stock / max(ctx["R0"], 1e-12)),
            "C_share": (C_val + C_own) / max(y, 1e-12), "G_share": G_val / max(y, 1e-12),
            "I_share": I_val / max(y, 1e-12), "C_own": C_own,
            "G_plan_share": float(rec["G_plan"][0]) / max(y, 1e-12),
            "xi_mean": float(np.mean(rec["xi_total"])),
            "excess_demand_gap": float(rec["excess_demand_gap"][0]),
            "agri_share": agri_share, "industry_share": industry_share,
            "services_share": services_share,
        }
        rows.append(row)
        ratio_history.append((row["unemployment_rate"], row["labor_share"],
                              row["capital_share"], row["deficit_to_gdp"]))
        if t % max(1, args.progress_every) == 0 or t == T - 1:
            line = (f"t={t} year={year} Y={y:.1f} unemp={row['unemployment_rate']:.3f} "
                    f"lab={row['labor_share']:.3f} def={row['deficit_to_gdp']:.3f} "
                    f"P={row['P_peasant']:.0f} E={row['E_formal']:.0f} "
                    f"R={row['resource_ratio']:.2f} dt={time.time()-t0:.1f}s")
            print(line, flush=True)
            with progress_path.open("a", encoding="utf-8") as pf:
                pf.write(line + "\n")

        crash_count = crash_count + 1 if row["unemployment_rate"] >= 0.90 else 0
        below_gdp_count = below_gdp_count + 1 if y < 0.10 * Y0_total else 0
        if crash_count >= 4:
            stop_reason = "systemic_collapse: unemployment>=90% for 4 quarters"
            stop_year, stop_quarter = year, t
            break
        if below_gdp_count >= 4:
            stop_reason = "systemic_collapse: real GDP<10% of initial for 4 quarters"
            stop_year, stop_quarter = year, t
            break
        if len(ratio_history) >= 40:
            arr = np.asarray(ratio_history[-40:], float)
            rng = np.max(np.abs(arr - arr.mean(axis=0)) /
                         np.maximum(1.0, np.abs(arr.mean(axis=0))), axis=0)
            if np.max(rng) < 1e-5 and t >= 80:
                stop_reason = "steady_state: core ratios stable for 40 quarters"
                stop_year, stop_quarter = year, t
                break

    gates = plausibility_gates(rows)
    cfg = resolved_config(pk, scenario, None)
    summary = {
        "model": "socsim M2.8 realism (dual economy + wage-productivity + Engel + household debt/assets + profit-investment)",
        "pack": "ussr_1922", "pack_version": pk.meta.version,
        "config_hash": config_hash(cfg),
        "initial_year": 1922, "max_years": args.max_years,
        "stop_reason": stop_reason, "stop_year": stop_year, "stop_quarter": stop_quarter,
        "quarters_run": len(rows), "elapsed_sec": round(time.time() - t0, 1),
        "initial_state": initial_state,
        "first_quarter_end": rows[0] if rows else None,
        "final": rows[-1] if rows else None,
        "plausibility_gates": gates,
        "stats": {
            "min_Y_total": min((r["Y_total"] for r in rows), default=None),
            "max_Y_total": max((r["Y_total"] for r in rows), default=None),
            "max_unemployment": max((r["unemployment_rate"] for r in rows), default=None),
            "max_unemployment_year": max(rows, key=lambda r: r["unemployment_rate"])["year"] if rows else None,
            "min_labor_share": min((r["labor_share"] for r in rows), default=None),
            "max_labor_share": max((r["labor_share"] for r in rows), default=None),
            "min_peasant_labor": min((r["P_peasant"] for r in rows), default=None),
            "max_resource_ratio": max((r["resource_ratio"] for r in rows), default=None),
            "min_resource_ratio": min((r["resource_ratio"] for r in rows), default=None),
            "max_abs_deficit_to_gdp": max((abs(r["deficit_to_gdp"]) for r in rows), default=None),
            "max_abs_debt_to_gdp": max((abs(r["debt_to_gdp"]) for r in rows), default=None),
            "max_household_debt_to_gdp": max((r["household_debt_to_gdp"] for r in rows), default=None),
            "max_household_assets_to_gdp": max((r["household_assets_to_gdp"] for r in rows), default=None),
            "max_excess_demand_gap": max((r["excess_demand_gap"] for r in rows), default=None),
            "min_xi_mean": min((r["xi_mean"] for r in rows), default=None),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    (OUT / "trajectory.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    if rows:
        with (OUT / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: summary[k] for k in ("stop_reason", "stop_year", "stop_quarter",
                                              "quarters_run", "elapsed_sec")},
                     ensure_ascii=False, indent=2))
    print("plausibility gates all_pass =", gates.get("all_pass"))
    hard_fail = str(stop_reason).startswith(
        ("invariant_violation", "runtime_breakdown", "numerical_divergence", "systemic_collapse"))
    if (not gates.get("all_pass")) or hard_fail:
        raise SystemExit(
            f"run failed verification: stop_reason={stop_reason}, gates_all_pass={gates.get('all_pass')}")


if __name__ == "__main__":
    main()
