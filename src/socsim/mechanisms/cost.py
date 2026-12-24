from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from socsim.cells import CalibratedBase, Grid
from socsim.mechanisms.production import SwitchState, evaluate_meso


@dataclass(frozen=True)
class LaborSolution:
    L: np.ndarray                 # (ni, no) 人头
    cost: np.ndarray              # (ni,) 工资成本
    success: bool
    starts: int


def _industry_eval(grid: Grid, base: CalibratedBase, p: dict[str, float],
                   L_trial: np.ndarray, KC: np.ndarray, KA: np.ndarray,
                   theta: float, ad_prev: np.ndarray, alpha: np.ndarray,
                   t: int, phi: float, x: np.ndarray | None,
                   g_i: np.ndarray | None) -> np.ndarray:
    ev = evaluate_meso(grid, base, p, L_trial, KC, KA, theta, ad_prev, alpha,
                       t=t, phi=phi, x=x, g_i=g_i, sw=SwitchState())
    return ev["Y_act"]


def solve_labor_demand(grid: Grid, base: CalibratedBase, p: dict[str, float],
                       KC: np.ndarray, KA: np.ndarray, theta: float,
                       ad_prev: np.ndarray, alpha: np.ndarray, t: int,
                       phi: float, x: np.ndarray | None, g_i: np.ndarray | None,
                       w_prev: np.ndarray, Y_target: np.ndarray,
                       L_init: np.ndarray | None = None, n_starts: int = 3) -> LaborSolution:
    """逐行业短跑联合成本最小化：12 个 L_{i,o}（共享 E/N 束），SLSQP + 多初值。

    变量按基期 L0 归一（l = L/L0），目标为工资成本；约束 A_i F_i >= Y^e_i。
    零基期就业单元固定为 0（用 mask）。
    """
    L0 = grid.L0
    ni, no = L0.shape
    L_out = np.zeros_like(L0, dtype=float)
    cost_out = np.zeros(ni, dtype=float)
    starts = 3
    ok = True
    for i in range(ni):
        target = float(Y_target[i])
        active = np.where(grid.mask[i])[0]
        if target <= 0.0 or len(active) == 0:
            continue
        if target < 0.0:
            raise ValueError(f"negative Y_target for industry {i}")
        base_l = L0[i, active]
        w_i = np.asarray(w_prev[i, active], float) * phi

        def make_L(l_rel: np.ndarray) -> np.ndarray:
            L_t = L_out.copy()
            L_t[i, active] = l_rel * base_l
            return L_t

        def objective(l_rel: np.ndarray) -> float:
            return float(np.dot(w_i, l_rel * base_l))

        def constraint(l_rel: np.ndarray) -> float:
            L_t = make_L(l_rel)
            y = _industry_eval(grid, base, p, L_t, KC, KA, theta, ad_prev, alpha,
                               t, phi, x, g_i)[i]
            return float(y - target)

        starts_l: list[np.ndarray] = []
        if L_init is not None:
            starts_l.append(np.maximum(np.asarray(L_init[i, active], float) / base_l, 0.0))
        scale = max(target / max(float(base.Y0[i]), 1e-12), 1e-6)
        starts_l.append(np.full(len(active), scale))
        starts_l.append(np.full(len(active), max(0.5 * scale, 1e-6)))
        starts_l = starts_l[:max(1, int(n_starts))]

        best = None
        for x0 in starts_l:
            res = minimize(objective, x0, method="SLSQP", bounds=[(0.0, None)] * len(active),
                           constraints=[{"type": "ineq", "fun": constraint}],
                           options={"maxiter": 120, "ftol": 1e-12, "disp": False})
            l_rel = np.maximum(res.x, 0.0)
            feas = constraint(l_rel)
            if feas >= -1e-6 * max(target, 1.0):
                val = objective(l_rel)
                if best is None or val < best[0] - 1e-12:
                    best = (val, l_rel, res.success)
        if best is None:
            ok = False
            # 回退：基期比例缩放，保持流程可继续但标记失败
            best_l = np.full(len(active), scale)
            best_val = objective(best_l)
        else:
            best_val, best_l, _ = best
        L_out[i, active] = best_l * base_l
        cost_out[i] = best_val
    return LaborSolution(L=L_out, cost=cost_out, success=ok, starts=starts)


def capital_targets(base: CalibratedBase, Y_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """长期 K 目标的 M2 占位近似：按目标产出/基期产出同比例缩放 K^C0/K^A0。

    ponytail: 尚未做长期联合成本最小化；基准点 K*=K0、需求比例近似；后续升级为长期求解器。
    """
    ratio = np.asarray(Y_target, float) / np.maximum(base.Y0, 1e-12)
    return base.KC0 * ratio, base.KA0 * ratio
