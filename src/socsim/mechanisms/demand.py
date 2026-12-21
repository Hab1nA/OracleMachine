from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from socsim.cells import CalibratedBase
from socsim.schema import Pack


@dataclass(frozen=True)
class SliceDemand:
    C: np.ndarray
    G: np.ndarray
    NX: np.ndarray
    delta_g: float


def slice_demand(pack: Pack, base: CalibratedBase, p: dict[str, float], active_cards) -> SliceDemand:
    """M1 切片需求：NX 按份额、G 随 policy.gov_spending 卡阶跃、C 为基线残差（固定）。
    基线（无卡）满足 C + G + NX = Y0（逐行业）。"""
    delta_g = 0.0
    for card in active_cards:
        if getattr(card, "type", None) == "policy.gov_spending":
            delta_g = float(card.delta_gdp_share)
    g_share_eff = float(p["g_share"]) + delta_g
    if g_share_eff < 0:
        raise ValueError("G would be negative: g_share + delta_g < 0")
    Y_pot = float(np.sum(base.Y0))
    nx_share = np.asarray(pack.data.demand.NX_share, float)
    g_share_vec = np.asarray(pack.data.demand.G_share, float)
    NX = nx_share * base.Y0
    G = g_share_eff * g_share_vec * Y_pot
    G0 = float(p["g_share"]) * g_share_vec * Y_pot
    C = base.Y0 - nx_share * base.Y0 - G0
    if np.any(C <= 0):
        raise ValueError("slice demand residual C must be positive; check NX_share/G_share/g_share")
    return SliceDemand(C=C, G=G, NX=NX, delta_g=delta_g)
