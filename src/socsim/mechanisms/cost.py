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


def _ces_grad(x: np.ndarray, w: np.ndarray, eta: float, c: float) -> np.ndarray:
    """归一化 CES 对输入的梯度 dC/dx_j（处理 eta→1、零权重与零值边界）。"""
    x = np.asarray(x, float); w = np.asarray(w, float)
    # 快速路径：正权重、正输入时与原始实现一致，避免回归旧包/基准的数值行为
    if np.all(w > 0.0) and np.all(x > 0.0):
        xs = np.maximum(x, 1e-300); cs = max(float(c), 1e-300)
        if abs(eta - 1.0) < 1e-12:
            return c * w / xs
        r = (eta - 1.0) / eta
        return w * np.power(xs / cs, r - 1.0)
    pos = w > 0.0
    xs = np.where(pos, np.maximum(x, 1e-300), 1.0); cs = max(float(c), 1e-300)
    if abs(eta - 1.0) < 1e-12:
        logv = np.clip(np.log(max(c, 1e-300)) + np.log(np.maximum(w, 1e-300)) - np.log(xs), -60.0, 60.0)
        return np.where(pos, np.exp(logv), 0.0)
    r = (eta - 1.0) / eta
    logratio = np.clip(np.log(xs / cs), -60.0, 60.0)
    logv = np.clip(np.log(np.maximum(w, 1e-300)) + (r - 1.0) * logratio, -60.0, 60.0)
    return np.where(pos, np.exp(logv), 0.0)


def _eval_grad_industry(grid: Grid, base: CalibratedBase, p: dict[str, float],
                        L_trial: np.ndarray, KC: np.ndarray, KA: np.ndarray,
                        theta: float, ad_prev: np.ndarray, alpha: np.ndarray,
                        t: int, phi: float, x: np.ndarray | None,
                        g_i: np.ndarray | None, i: int):
    """返回 (Y_act_i, dY/dL_i (no,), dY/dKC_i, dY/dKA_i)，解析链式梯度。"""
    ev = evaluate_meso(grid, base, p, L_trial, KC, KA, theta, ad_prev, alpha,
                       t=t, phi=phi, x=x, g_i=g_i, sw=SwitchState())
    y = float(ev["Y_act"][i])
    L0 = grid.L0; x0 = grid.x
    x_i = x0[i] if x is None else np.asarray(x, float)[i]
    L_i = np.asarray(L_trial, float)[i]
    safe_L0 = np.where(grid.mask[i], L0[i], 1.0)
    base_ratio = np.where(grid.mask[i], L_i / safe_L0, 0.0)
    e_ratio = np.where(grid.mask[i], (x_i / x0[i]) * (phi * base_ratio), 0.0)
    n_ratio = np.where(grid.mask[i], ((1.0 - x_i) / (1.0 - x0[i])) * (phi * base_ratio), 0.0)
    u_LE = float(ev["u_L_E"][i]); u_LN = float(ev["u_L_N"][i]); u_ai = float(ev["u_ai"][i])
    u_E = float(ev["u_E"][i]); u_Z = float(ev["u_Z"][i]); u_KC = float(ev["u_KC"][i])
    u_F = float(ev["u_F"][i]); A = float(ev["A"][i]); Y0i = float(base.Y0[i])
    alpha_i = float(np.asarray(alpha, float)[i])
    d_uLE = _ces_grad(e_ratio, base.s_E[i], float(p["sigma_L"]), u_LE)
    d_uLN = _ces_grad(n_ratio, base.s_N[i], float(p["sigma_L"]), u_LN)
    d_uE = _ces_grad(np.array([u_LE, u_ai]), np.array([1.0 - base.omega[i], base.omega[i]]),
                     float(p["rho"]), u_E)
    d_uZ = _ces_grad(np.array([u_E, u_LN]), np.array([alpha_i, 1.0 - alpha_i]),
                     float(p["sigma"]), u_Z)
    d_uF = _ces_grad(np.array([u_KC, u_Z]), np.array([base.psi[i], 1.0 - base.psi[i]]),
                     float(p["kappa"]), u_F)
    pref = Y0i * A * d_uF[1]
    dY_dLE = pref * d_uZ[0] * d_uE[0]
    dY_dLN = pref * d_uZ[1]
    dL = np.zeros(len(grid.occupations), dtype=float)
    active = grid.mask[i]
    dL[active] = (dY_dLE * d_uLE[active] * (x_i[active] / x0[i][active]) * phi / safe_L0[active]
                  + dY_dLN * d_uLN[active] * ((1.0 - x_i[active]) / (1.0 - x0[i][active])) * phi / safe_L0[active])
    dKC = Y0i * A * d_uF[0] / max(float(base.KC0[i]), 1e-300)
    dKA = pref * d_uZ[0] * d_uE[1] * theta / max(float(base.theta0 * base.KA0[i]), 1e-300)
    return y, dL, float(dKC), float(dKA)


def solve_labor_demand(grid: Grid, base: CalibratedBase, p: dict[str, float],
                       KC: np.ndarray, KA: np.ndarray, theta: float,
                       ad_prev: np.ndarray, alpha: np.ndarray, t: int,
                       phi: float, x: np.ndarray | None, g_i: np.ndarray | None,
                       w_prev: np.ndarray, Y_target: np.ndarray,
                       L_init: np.ndarray | None = None, n_starts: int = 3,
                       robust: bool = False) -> LaborSolution:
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
        # 变量按目标规模归一：u = L / (L0 * s)，u=1 对应基期比例缩放到目标产出
        s = max(target / max(float(base.Y0[i]), 1e-12), 1e-9)

        def make_L(u: np.ndarray) -> np.ndarray:
            L_t = L_out.copy()
            L_t[i, active] = u * base_l * s
            return L_t

        def objective(u: np.ndarray) -> float:
            return float(s * np.dot(w_i, u * base_l))

        def objective_jac(u: np.ndarray) -> np.ndarray:
            return s * w_i * base_l

        cache = {"u": None, "y": None, "g": None}

        def constraint_and_grad(u: np.ndarray):
            if cache["u"] is not None and np.array_equal(cache["u"], u):
                return cache["y"], cache["g"]
            L_t = make_L(u)
            y_i, dL, _, _ = _eval_grad_industry(grid, base, p, L_t, KC, KA, theta,
                                                ad_prev, alpha, t, phi, x, g_i, i)
            g = dL[active] * base_l * s / target
            y = y_i / target - 1.0
            cache["u"] = np.array(u, copy=True); cache["y"] = y; cache["g"] = g
            return y, g

        def constraint(u: np.ndarray) -> float:
            return float(constraint_and_grad(u)[0])

        def constraint_jac(u: np.ndarray) -> np.ndarray:
            return constraint_and_grad(u)[1]

        starts_u: list[np.ndarray] = []
        if L_init is not None:
            u_cur = np.maximum(np.asarray(L_init[i, active], float) / (base_l * s), 0.0)
            if robust:
                # 由当前劳动按目标产出缺口放大到可行邻域，避免 SLSQP 从远点/不可行点发散
                feas_try = 1.0
                for _ in range(24):
                    if constraint(feas_try * u_cur) >= -1e-9:
                        break
                    feas_try *= 1.2
                starts_u.append(feas_try * u_cur)
            starts_u.append(u_cur)
        starts_u.append(np.ones(len(active)))
        starts_u.append(np.full(len(active), 0.5))
        starts_u = starts_u[:max(1, int(n_starts))]

        best = None
        for u0 in starts_u:
            res = minimize(objective, u0, method="SLSQP", bounds=[(0.0, None)] * len(active),
                           jac=objective_jac,
                           constraints=[{"type": "ineq", "fun": constraint, "jac": constraint_jac}],
                           options={"maxiter": 200 if robust else 120, "ftol": 1e-12, "disp": False})
            u_best = np.maximum(res.x, 0.0)
            feas = constraint(u_best)
            if feas >= -1e-6:
                val = objective(u_best)
                if best is None or val < best[0] - 1e-12:
                    best = (val, u_best, res.success)
            # 若数值优化失败但初始点本身可行，保留其作为可行候选（仅稳健模式）
            if robust and best is None and constraint(u0) >= -1e-9:
                best = (objective(u0), u0, False)
        if best is None:
            ok = False
            # 回退：基期比例按目标缩放，保持流程可继续但标记失败
            best_u = np.ones(len(active))
            best_val = objective(best_u)
        else:
            best_val, best_u, _ = best
        L_out[i, active] = best_u * base_l * s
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
        s = max(target / max(float(base.Y0[i]), 1e-12), 1e-9)

        def unpack(z):
            l_rel = np.maximum(z[:len(active)], 0.0)
            kc_rel = max(float(z[len(active)]), 0.0)
            ka_rel = max(float(z[len(active) + 1]), 0.0)
            return l_rel, kc_rel, ka_rel

        def make_state(z):
            l_rel, kc_rel, ka_rel = unpack(z)
            L_t = np.zeros_like(L0)
            L_t[i, active] = l_rel * base_l * s
            KC_t = np.zeros(ni); KC_t[i] = kc_rel * kc0 * s
            KA_t = np.zeros(ni); KA_t[i] = ka_rel * ka0 * s
            return L_t, KC_t, KA_t

        def objective(z):
            l_rel, kc_rel, ka_rel = unpack(z)
            return float(s * (np.dot(w_i, l_rel * base_l) + r_C * kc0 * kc_rel
                              + float(r_A[i]) * ka0 * ka_rel))

        def objective_jac(z):
            return s * np.concatenate([w_i * base_l, [r_C * kc0, float(r_A[i]) * ka0]])

        cache = {"z": None, "y": None, "g": None}

        def constraint_and_grad(z):
            z = np.asarray(z, float)
            if cache["z"] is not None and np.array_equal(cache["z"], z):
                return cache["y"], cache["g"]
            L_t, KC_t, KA_t = make_state(z)
            L_t[i] = np.where(grid.mask[i], L_t[i], L0[i])
            KC_use = np.where(np.arange(ni) == i, KC_t, base.KC0)
            KA_use = np.where(np.arange(ni) == i, KA_t, base.KA0)
            y_i, dL, dKC, dKA = _eval_grad_industry(grid, base, p, L_t, KC_use, KA_use,
                                                    theta, ad_prev, alpha, t, phi, x, g_i, i)
            g = np.concatenate([dL[active] * base_l * s, [dKC * kc0 * s, dKA * ka0 * s]]) / target
            y = y_i / target - 1.0
            cache["z"] = np.array(z, copy=True); cache["y"] = y; cache["g"] = g
            return y, g

        def constraint(z):
            return float(constraint_and_grad(z)[0])

        def constraint_jac(z):
            return constraint_and_grad(z)[1]

        starts_z = [
            np.ones(len(active) + 2),
            np.full(len(active) + 2, 0.5),
        ]
        starts_z = starts_z[:max(1, int(n_starts))]
        bounds = [(0.0, None)] * (len(active) + 2)
        best = None
        for z0 in starts_z:
            res = minimize(objective, z0, method="SLSQP", bounds=bounds, jac=objective_jac,
                           constraints=[{"type": "ineq", "fun": constraint, "jac": constraint_jac}],
                           options={"maxiter": 150, "ftol": 1e-11, "disp": False})
            z = np.maximum(res.x, 0.0)
            feas = constraint(z)
            if feas >= -1e-5:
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
        L_out[i, active] = l_rel * base_l * s
        KC_out[i] = kc_rel * kc0 * s
        KA_out[i] = ka_rel * ka0 * s
        cost_out[i] = best_val
    return LongRunSolution(L=L_out, KC=KC_out, KA=KA_out, cost=cost_out,
                           success=ok, starts=n_starts)


def capital_targets(base: CalibratedBase, Y_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """兼容旧调用：长期 K* 的基期比例近似（M2 完整版请使用 solve_long_run）。"""
    ratio = np.asarray(Y_target, float) / np.maximum(base.Y0, 1e-12)
    return base.KC0 * ratio, base.KA0 * ratio
