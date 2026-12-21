from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from socsim.cells import CalibratedBase, Grid


def ces(x: np.ndarray, w: np.ndarray, eta: float) -> np.ndarray:
    """归一化 CES：C(x; w, eta) = (Σ_j w_j x_j^((eta-1)/eta))^(eta/(eta-1))；Σ_j w_j = 1。
    eta=1 为加权几何均值（对数空间）。x, w 最后一维为输入维。"""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if np.any(w < 0) or np.max(np.abs(w.sum(axis=-1) - 1.0)) > 1e-9:
        raise ValueError("CES weights must be non-negative and sum to 1")
    if abs(eta - 1.0) < 1e-12:
        return np.exp((w * np.log(x)).sum(axis=-1))
    r = (eta - 1.0) / eta
    return np.power((w * np.power(x, r)).sum(axis=-1), 1.0 / r)


@dataclass(frozen=True)
class SwitchState:
    substitution: bool = True
    complementarity: bool = True


def evaluate(grid: Grid, base: CalibratedBase, p: dict[str, float],
             L: np.ndarray, KC: np.ndarray, KA: np.ndarray, theta: float,
             ad_prev: np.ndarray, sw: SwitchState) -> dict[str, np.ndarray]:
    """按 spec 式 (1)–(5) 的归一化相对形式评估 Y^act、ad 与 A。"""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        L = np.asarray(L, float)
        u_c = np.where(grid.mask, L / np.where(grid.mask, grid.L0, 1.0), 0.0)
        u_L_E = ces(u_c, base.s_E, p["sigma_L"])
        u_L_N = ces(u_c, base.s_N, p["sigma_L"])
        u_ai = theta * np.asarray(KA, float) / (base.theta0 * base.KA0)

        if sw.substitution:
            rho = float(p["rho"])
            u_E = ces(np.stack([u_L_E, u_ai], axis=-1),
                      np.stack([1.0 - base.omega, base.omega], axis=-1), rho)
            r = (rho - 1.0) / rho
            ai_safe = np.where(u_ai > 0, u_ai, 1.0)
            ai_r = np.where(u_ai > 0, np.power(ai_safe, r),
                            np.where(r < 0, np.inf, np.where(r == 0, 1.0, 0.0)))
            denom = (1.0 - base.omega) * np.power(u_L_E, r) + base.omega * ai_r
            num = base.omega * ai_r
            ok = np.isfinite(denom) & (denom > 0)
            ad = np.where(ok, num / np.where(ok, denom, 1.0), 0.0)
        else:
            u_E = u_L_E
            ad = np.zeros_like(u_ai)

        u_Z = ces(np.stack([u_E, u_L_N], axis=-1),
                  np.stack([base.alpha, 1.0 - base.alpha], axis=-1), float(p["sigma"]))
        u_KC = np.asarray(KC, float) / base.KC0
        u_F = ces(np.stack([u_KC, u_Z], axis=-1),
                  np.stack([base.psi, 1.0 - base.psi], axis=-1), float(p["kappa"]))
        if sw.substitution and sw.complementarity:
            A = np.exp(float(p["kappa_comp"]) * (np.asarray(ad_prev, float) - base.ad0))
        else:
            A = np.ones_like(u_F)
        Y_act = base.Y0 * A * u_F
        return {"u_L_E": u_L_E, "u_L_N": u_L_N, "u_ai": u_ai, "u_E": u_E, "u_Z": u_Z,
                "u_KC": u_KC, "u_F": u_F, "ad": ad, "A": A, "Y_act": Y_act}


@dataclass(frozen=True)
class Allocation:
    Yd: np.ndarray
    Y: np.ndarray
    xi: np.ndarray        # 行业实现率 ξ_j ∈ [0,1]（未受限=1）
    ED: np.ndarray        # 未满足需求
    C_r: np.ndarray
    G_r: np.ndarray
    NX_r: np.ndarray
    u: np.ndarray         # u_j = Y_j / Y^act_j ∈ [0,1]


def allocate_slice(Y_act, C, G, NX) -> Allocation:
    """切片版配给 + 规则 R（无投资：E^I=0、D^inv=0、r'_j=ξ_j）。"""
    Y_act = np.asarray(Y_act, float); C = np.asarray(C, float)
    G = np.asarray(G, float); NX = np.asarray(NX, float)
    Yd = C + G + NX
    Y = np.minimum(Yd, Y_act)
    xi = np.where(Yd > 0, Y / np.where(Yd > 0, Yd, 1.0), 1.0)
    ED = np.maximum(0.0, Yd - Y_act)
    C_r, G_r, NX_r = xi * C, xi * G, xi * NX
    u = np.where(Y_act > 0, Y / np.where(Y_act > 0, Y_act, 1.0), 0.0)
    return Allocation(Yd=Yd, Y=Y, xi=xi, ED=ED, C_r=C_r, G_r=G_r, NX_r=NX_r, u=u)
