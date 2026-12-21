from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from socsim.schema import Pack


@dataclass(frozen=True)
class Grid:
    industries: tuple[str, ...]
    occupations: tuple[str, ...]
    L0: np.ndarray   # (ni, no)
    w0: np.ndarray   # (ni, no)
    x: np.ndarray    # (ni, no)
    mask: np.ndarray # (ni, no) bool: L0 > 0

    @classmethod
    def from_pack(cls, pack: Pack) -> "Grid":
        L0 = np.asarray(pack.data.employment, float)
        w0 = np.asarray(pack.data.wages, float)
        x = np.asarray(pack.data.exposure, float)
        return cls(tuple(pack.industries), tuple(pack.occupations), L0, w0, x, L0 > 0)


@dataclass(frozen=True)
class CalibratedBase:
    s_E: np.ndarray; s_N: np.ndarray          # (ni, no)，行和=1，零就业单元为 0
    omega: np.ndarray; alpha: np.ndarray; psi: np.ndarray   # (ni,)
    V_E: np.ndarray; V_N: np.ndarray; V_A: np.ndarray
    V_Z: np.ndarray; V_F: np.ndarray
    KC0: np.ndarray; KA0: np.ndarray; Y0: np.ndarray
    r_C: float; r_A0: float
    theta0: float; q_A0: float; ad0: float


def calibrate(pack: Pack, grid: Grid) -> CalibratedBase:
    p = {k: v.value for k, v in pack.params.items()}
    r_C = p["r"] + p["delta_C"]
    theta0, q_A0 = p["theta0"], p["q_A0"]
    r_A0 = (p["r"] + p["delta_A"]) * q_A0
    ad0 = p["ai_share_0"]

    wL = grid.w0 * grid.L0 * grid.mask
    we = wL * grid.x * grid.mask
    wn = wL * (1.0 - grid.x) * grid.mask
    V_E = we.sum(axis=1)
    V_N = wn.sum(axis=1)
    if np.any(V_E <= 0) or np.any(V_N <= 0):
        raise ValueError("each industry needs positive exposed and non-exposed wage bills")
    s_E = we / V_E[:, None]
    s_N = wn / V_N[:, None]

    # AI 成本份额锚定 ai_share_0：V_A = ad0/(1-ad0) * V_E
    V_A = ad0 / (1.0 - ad0) * V_E
    KA0 = V_A / r_A0
    omega = V_A / (V_E + V_A)
    V_Z = V_E + V_A + V_N
    alpha = (V_E + V_A) / V_Z
    KC0 = np.asarray(pack.data.capital_C, float)
    V_F = r_C * KC0 + V_Z
    psi = r_C * KC0 / V_F
    Y0 = V_F.copy()
    return CalibratedBase(s_E=s_E, s_N=s_N, omega=omega, alpha=alpha, psi=psi,
                          V_E=V_E, V_N=V_N, V_A=V_A, V_Z=V_Z, V_F=V_F,
                          KC0=KC0, KA0=KA0, Y0=Y0, r_C=r_C, r_A0=r_A0,
                          theta0=theta0, q_A0=q_A0, ad0=ad0)
