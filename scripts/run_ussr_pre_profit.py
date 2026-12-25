"""复现 M2.7 的 pre-profit 200 年对照：关闭利润—投资渠道（investment_profit_sensitivity=0）。

只使用 1922 年起点 + 一般先验，不读取任何 1922 年后历史数据。输出 summary.json，
包含与主轨迹一致的统计、门禁与 config_hash；用于核对归档
artifacts/ussr_1922/v0.4_m27/pre_profit_200y_summary.json。
注意：归档 artifacts/ussr_1922/v0.4_m27/pre_profit_200y_summary.json 的 M2.7 数值
（config_hash=bba368ed…）只在 commit 2c6101f（pack v0.4、M2.7 代码）可复现；在更高版本
（如 v0.5/M2.8）运行本脚本会得到当前模型的 pre-profit 对照，结果 note 会记录实际 pack_version。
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
from socsim.runner import config_hash, resolved_config
from socsim.schema import Horizon, Scenario

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ussr_1922_pre_profit_200y" / "summary.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-years", type=int, default=200)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    pk = load_pack(ROOT / "packs" / "ussr_1922" / "pack.yaml")
    rb = pk.data.realism.model_copy(update={"investment_profit_sensitivity": 0.0})
    pk = pk.model_copy(update={"data": pk.data.model_copy(update={"realism": rb})})
    validate_pack(pk)
    sc = Scenario(name="ussr_1922 pre-profit comparison (M2.7)", pack=pk.meta.name,
                  seed=42, horizon=Horizon(start_year=1922, years=args.max_years), cards=[])
    validate_scenario(sc, pk, engine="meso")
    st, ctx = _initial_state_realism(pk, sc)
    rows = []
    t0 = time.time()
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
    u = np.array([r["unemployment_rate"] for r in rows])
    ls = np.array([r["labor_share"] for r in rows])
    cfg = resolved_config(pk, sc, None)
    out = {
        "note": (f"pre-profit comparison on pack v{pk.meta.version}: investment_profit_sensitivity=0, "
                 "1922 start, 200y, seed=42; M2.7 archive requires commit 2c6101f/pack v0.4"),
        "model": f"socsim pack v{pk.meta.version} without profit-investment channel (pre-profit comparison)",
        "pack_version": pk.meta.version,
        "config_hash": config_hash(cfg),
        "seed": 42, "years": args.max_years,
        "elapsed_sec": round(time.time() - t0, 1),
        "Y_initial": float(Y[0]), "Y_final": float(Y[-1]),
        "labor_share_min": float(ls.min()), "labor_share_max": float(ls.max()),
        "unemployment_max": float(u.max()),
        "household_debt_ratio_max": float(max(r["household_debt_to_gdp"] for r in rows)),
        "gates_all_pass": bool(g.get("all_pass")),
        "plausibility": g,
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("Y_final", "labor_share_max", "unemployment_max",
                       "household_debt_ratio_max", "gates_all_pass", "config_hash")},
                     ensure_ascii=False, indent=2))
    if not g.get("all_pass"):
        raise SystemExit("pre-profit comparison failed plausibility gates")


if __name__ == "__main__":
    main()
