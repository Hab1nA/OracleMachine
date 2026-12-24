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


@dataclass(frozen=True)
class LongRunSolution:
    L: np.ndarray            # (ni, no) 长期成本最小化劳动
    KC: np.ndarray           # (ni,) 长期 K^C*
    KA: np.ndarray           # (ni,) 长期 K^A*
    cost: np.ndarray         # (ni,)
    success: bool
    starts: int


def solve_long_run(grid: Grid, base: CalibratedBase, p: dict[str, float],
                   theta: float, ad_prev: np.ndarray, alpha: np.ndarray, t: int, phi: float,
                   x: np.ndarray | None, g_i: np.ndarray | None,
                   w_prev: np.ndarray, Y_target: np.ndarray,
                   r_C: float, r_A: np.ndarray,
                   n_starts: int = 3) -> LongRunSolution:
    """长期联合成本最小化（式 J 长期版）：逐行业选择 (L 12 维, K^C, K^A) 使成本最小，
    满足 A_i F_i >= Y^e_i。变量按基期量归一：l=L/L0, kC=KC/KC0, kA=KA/KA0。"""
    L0 = grid.L0
    ni, no = L0.shape
    L_out = np.zeros_like(L0, dtype=float)
    KC_out = np.zeros(ni, dtype=float)
    KA_out = np.zeros(ni, dtype=float)
    cost_out = np.zeros(ni, dtype=float)
    ok = True
    for i in range(ni):
        target = float(Y_target[i])
        active = np.where(grid.mask[i])[0]
        if target <= 0.0 or len(active) == 0:
            continue
        base_l = L0[i, active]
        w_i = np.asarray(w_prev[i, active], float) * phi
        kc0 = max(float(base.KC0[i]), 1e-12)
        ka0 = max(float(base.KA0[i]), 1e-12)

        def unpack(z):
            l_rel = np.maximum(z[:len(active)], 0.0)
            kc_rel = max(float(z[len(active)]), 0.0)
            ka_rel = max(float(z[len(active) + 1]), 0.0)
            return l_rel, kc_rel, ka_rel

        def make_state(z):
            l_rel, kc_rel, ka_rel = unpack(z)
            L_t = np.zeros_like(L0)
            L_t[i, active] = l_rel * base_l
            KC_t = np.zeros(ni); KC_t[i] = kc_rel * kc0
            KA_t = np.zeros(ni); KA_t[i] = ka_rel * ka0
            return L_t, KC_t, KA_t

        def objective(z):
            l_rel, _, _ = unpack(z)
            return float(np.dot(w_i, l_rel * base_l) + r_C * kc0 * max(float(z[len(active)]), 0.0)
                         + float(r_A[i]) * ka0 * max(float(z[len(active) + 1]), 0.0))

        def constraint(z):
            L_t, KC_t, KA_t = make_state(z)
            L_t[i] = np.where(grid.mask[i], L_t[i], L0[i])
            KC_use = np.where(np.arange(ni) == i, KC_t, base.KC0)
            KA_use = np.where(np.arange(ni) == i, KA_t, base.KA0)
            y = _industry_eval(grid, base, p, L_t, KC_use, KA_use, theta,
                               ad_prev, alpha, t, phi, x, g_i)[i]
            return float(y - target)

        scale = max(target / max(float(base.Y0[i]), 1e-12), 1e-6)
        starts_z = []
        starts_z.append(np.concatenate([np.full(len(active), scale), [scale, scale]]))
        starts_z.append(np.concatenate([np.ones(len(active)), [1.0, 1.0]]))
        starts_z.append(np.concatenate([np.full(len(active), max(0.5 * scale, 1e-6)),
                                        [max(0.5 * scale, 1e-6), max(0.5 * scale, 1e-6)]]))
        starts_z = starts_z[:max(1, int(n_starts))]
        bounds = [(0.0, None)] * (len(active) + 2)
        best = None
        for z0 in starts_z:
            res = minimize(objective, z0, method="SLSQP", bounds=bounds,
                           constraints=[{"type": "ineq", "fun": constraint}],
                           options={"maxiter": 150, "ftol": 1e-11, "disp": False})
            z = np.maximum(res.x, 0.0)
            feas = constraint(z)
            if feas >= -1e-5 * max(target, 1.0):
                val = objective(z)
                if best is None or val < best[0] - 1e-12:
                    best = (val, z)
        if best is None:
            ok = False
            z_best = starts_z[0]
            best_val = objective(z_best)
        else:
            best_val, z_best = best
        l_rel, kc_rel, ka_rel = unpack(z_best)
        L_out[i, active] = l_rel * base_l
        KC_out[i] = kc_rel * kc0
        KA_out[i] = ka_rel * ka0
        cost_out[i] = best_val
    return LongRunSolution(L=L_out, KC=KC_out, KA=KA_out, cost=cost_out,
                           success=ok, starts=n_starts)


def capital_targets(base: CalibratedBase, Y_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """兼容旧调用：长期 K* 的基期比例近似（M2 完整版请使用 solve_long_run）。"""
    ratio = np.asarray(Y_target, float) / np.maximum(base.Y0, 1e-12)
    return base.KC0 * ratio, base.KA0 * ratio
