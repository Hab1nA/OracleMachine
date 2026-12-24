from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import numpy as np
from socsim.accounting import Check, assert_checks, slice_checks
from socsim.cells import CalibratedBase, Grid, calibrate
from socsim.mechanisms.demand import slice_demand
from socsim.mechanisms.production import SwitchState, allocate_slice, evaluate
from socsim.pack import annual_to_quarter_rate, validate_pack, validate_scenario
from socsim.schema import Pack, Scenario


@dataclass
class RunResult:
    pack_name: str
    scenario_name: str
    quarters: list[int]
    series: dict[str, np.ndarray]
    checks: list[tuple[int, list[Check]]]
    meta: dict = field(default_factory=dict)


def resolved_config(pack: Pack, scenario: Scenario, ablation: str | None) -> dict:
    return {
        "pack": pack.model_dump(mode="json"),
        "scenario": scenario.model_dump(mode="json"),
        "ablation": ablation,
    }


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_manifest(pack: Pack, scenario: Scenario, res: RunResult,
                 observations_hash: str | None = None) -> dict:
    """运行清单：不参与 config_hash，只用于审计/版本追踪。"""
    from socsim import __version__
    out = {
        "socsim_version": __version__,
        "pack_name": pack.meta.name,
        "pack_version": pack.meta.version,
        "theory_commitment": pack.meta.theory_commitment,
        "config_hash": res.meta["config_hash"],
        "seed": int(scenario.seed),
        "n_quarters": int(res.meta["n_quarters"]),
    }
    if observations_hash is not None:
        out["observations_hash"] = observations_hash
    return out


def _card_active(card, t: int, start_year: int) -> bool:
    lead = (int(card.start_year) - start_year) * 4
    impl = getattr(card, "implementation", None)
    if impl is not None:
        lead += int(impl.lag_quarters)
    return lead <= t


def run_slice(pack: Pack, scenario: Scenario, ablation: str | None = None) -> RunResult:
    if ablation not in (None, "substitution", "complementarity"):
        raise ValueError(f"unknown ablation channel: {ablation!r}")
    validate_pack(pack)
    validate_scenario(scenario, pack)

    grid = Grid.from_pack(pack)
    base: CalibratedBase = calibrate(pack, grid)
    p = {k: v.value for k, v in pack.params.items()}
    sw = SwitchState(substitution=(ablation != "substitution"),
                     complementarity=(ablation != "complementarity"))
    g_theta_q = annual_to_quarter_rate(p["theta_growth_annual"])

    start = scenario.horizon.start_year
    T = 4 * scenario.horizon.years
    ni = len(grid.industries)
    L = grid.L0.copy(); KC = base.KC0.copy(); KA = base.KA0.copy()
    ad_prev = np.full(ni, base.ad0)
    W = (grid.w0 * grid.L0 * grid.mask).sum(axis=1)   # 切片：工资/就业固定

    rec: dict[str, list] = defaultdict(list)
    checks_all: list[tuple[int, list[Check]]] = []
    quarters: list[int] = []

    for t in range(T):
        year = start + t // 4
        quarters.append(year * 4 + (t % 4))
        active = [c for c in scenario.cards if _card_active(c, t, start)]
        dem = slice_demand(pack, base, p, active)
        theta_t = base.theta0 * (1.0 + g_theta_q) ** t
        ev = evaluate(grid, base, p, L, KC, KA, theta_t, ad_prev, sw)
        al = allocate_slice(ev["Y_act"], dem.C, dem.G, dem.NX)
        GOS = al.Y - W     # p=1，T^A=0
        H = 13.0 * float(p["h_base"]) * float(L.sum())   # 万小时/季（L 单位：万人；13 周/季）
        q = {"Y": al.Y, "Yact": ev["Y_act"], "Yd": al.Yd, "u": al.u, "xi": al.xi, "ED": al.ED,
             "Cr": al.C_r, "Gr": al.G_r, "NXr": al.NX_r, "W": W, "GOS": GOS, "T_A": np.zeros(ni)}
        ch = slice_checks(q)
        assert_checks(ch, t)
        checks_all.append((t, ch))
        for k in ("Y", "Yact", "Yd", "u", "xi", "ED", "Cr", "Gr", "NXr", "W", "GOS"):
            rec[k].append(np.array(q[k]))
        rec["ad"].append(ev["ad"]); rec["A"].append(ev["A"])
        rec["G_plan"].append(dem.G_plan)
        rec["G_impl"].append(dem.G)
        rec["H"].append(np.array([H]))
        ad_prev = ev["ad"]

    cfg = resolved_config(pack, scenario, ablation)
    meta = {"config_hash": config_hash(cfg), "resolved_config": cfg,
            "seed": scenario.seed, "ablation": ablation, "n_quarters": T}
    series = {k: np.stack(v) for k, v in rec.items()}
    return RunResult(pack.meta.name, scenario.name, quarters, series, checks_all, meta)
