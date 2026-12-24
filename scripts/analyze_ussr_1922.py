"""对 runs/ussr_1922_200y_realism/trajectory.csv 做一般社会科学规律的一致性检查。

不是对现实历史轨迹的拟合检验；只检查轨迹是否违背基本理论/会计规律：
- 劳动份额有界且不向 0/1 单边坍塌；
- 实际工资与劳动生产率同向；
- 产出增长与失业变化呈负向（Okun 方向）；
- 失业率有界、财政可持续、资源非负、长期增长不爆炸；
- 城市化（小农份额下降）与结构转型方向合理。
"""
from __future__ import annotations
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "runs" / "ussr_1922_200y_realism" / "trajectory.csv"
OUT = ROOT / "runs" / "ussr_1922_200y_realism" / "stylized_facts.json"


def _annual(rows: list[dict]) -> list[dict]:
    by = {}
    for r in rows:
        by.setdefault(int(r["year"]), []).append(r)
    out = []
    for y in sorted(by):
        rs = by[y]
        out.append({k: float(np.mean([float(r[k]) for r in rs])) for k in rs[0]
                    if k not in ("quarter", "year", "q")})
        out[-1]["year"] = y
    return out


def main() -> None:
    rows = list(csv.DictReader(TRAJ.open(encoding="utf-8")))
    for r in rows:
        r["year"] = int(r["year"]); r["q"] = int(r["q"]); r["quarter"] = int(r["quarter"])
        for k in r:
            if k not in ("year", "q", "quarter"):
                r[k] = float(r[k])
    ann = _annual(rows)
    y = np.array([a["Y_total"] for a in ann])
    w = np.array([a["w_avg"] for a in ann])
    prod = np.array([a["prod"] for a in ann])
    u = np.array([a["unemployment_rate"] for a in ann])
    ls = np.array([a["labor_share"] for a in ann])
    g = np.diff(np.log(y))
    gu = np.diff(u)
    gw = np.diff(np.log(w))
    gp = np.diff(np.log(prod))

    def corr(a, b):
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    # Okun direction: growth high → unemployment change negative
    okun_corr = corr(g, gu)
    okun_slope = None
    if len(g) >= 3 and np.std(gu) > 1e-12:
        okun_slope = float(np.polyfit(gu, g, 1)[0])
    wage_prod_corr = corr(gw, gp)
    wage_prod_slope = None
    if len(gw) >= 3 and np.std(gp) > 1e-12:
        wage_prod_slope = float(np.polyfit(gp, gw, 1)[0])

    # 20-year growth windows
    windows = {}
    for a in range(1922, 2122, 20):
        ra = [r for r in ann if r["year"] == a]
        rb = [r for r in ann if r["year"] == a + 20]
        if ra and rb:
            windows[f"{a}-{a+20}"] = float((rb[0]["Y_total"] / ra[0]["Y_total"]) ** (1 / 20) - 1)

    # 小农份额下降方向：报告下降总幅度与反转年份数
    peasant = np.array([a["peasant_share"] for a in ann])
    reversals = int(np.sum(np.diff(peasant) > 0.005))
    facts = {
        "years": [int(ann[0]["year"]), int(ann[-1]["year"])],
        "Y_total_initial": float(y[0]), "Y_total_final": float(y[-1]),
        "annual_growth_200y": float((y[-1] / y[0]) ** (1 / len(g)) - 1),
        "annual_growth_windows": windows,
        "labor_share_mean": float(ls.mean()), "labor_share_std": float(ls.std()),
        "labor_share_min": float(ls.min()), "labor_share_max": float(ls.max()),
        "unemployment_mean": float(u.mean()), "unemployment_max": float(u.max()),
        "unemployment_max_year": int(ann[int(np.argmax(u))]["year"]),
        "okun_corr_annual": okun_corr, "okun_slope_growth_per_du": okun_slope,
        "wage_productivity_corr_annual": wage_prod_corr,
        "wage_productivity_slope": wage_prod_slope,
        "wage_productivity_ratio_final_over_initial":
            float((w[-1] / w[0]) / (prod[-1] / prod[0])),
        "peasant_share_initial": float(peasant[0]), "peasant_share_final": float(peasant[-1]),
        "peasant_share_reversal_years": reversals,
        "debt_ratio_min": float(min(a["debt_to_gdp"] for a in ann)),
        "debt_ratio_max": float(max(a["debt_to_gdp"] for a in ann)),
        "deficit_ratio_abs_max": float(max(abs(a["deficit_to_gdp"]) for a in ann)),
        "resource_ratio_min": float(min(a["resource_ratio"] for a in ann)),
        "consumption_share_mean": float(np.mean([a["C_share"] for a in ann])),
        "investment_share_mean": float(np.mean([a["I_share"] for a in ann])),
        "government_share_mean": float(np.mean([a["G_share"] for a in ann])),
    }
    checks = {
        "labor_share_bounded": bool(0.40 <= ls.min() and ls.max() <= 0.70),
        "wage_tracks_productivity": bool(wage_prod_corr is not None and wage_prod_corr > 0.5),
        "okun_direction": bool(okun_corr is None or okun_corr < 0.0),
        "unemployment_bounded": bool(u.min() >= 0 and u.max() <= 0.35),
        "fiscal_sustainable": bool(facts["deficit_ratio_abs_max"] <= 0.05 and
                                   abs(facts["debt_ratio_min"]) <= 1.0 and
                                   abs(facts["debt_ratio_max"]) <= 1.0),
        "resource_nonnegative": bool(facts["resource_ratio_min"] >= 0.0),
        "growth_bounded": bool(all(-0.05 <= x <= 0.08 for x in windows.values())),
    }
    facts["checks"] = checks
    facts["all_pass"] = all(checks.values())
    OUT.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(facts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
