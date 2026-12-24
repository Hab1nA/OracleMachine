from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from socsim.cells import CalibratedBase
from socsim.schema import Pack


@dataclass(frozen=True)
class SliceDemand:
    C: np.ndarray
    G: np.ndarray         # 政策执行后（乘 realization_rate）的政府购买
    NX: np.ndarray
    delta_g: float        # 有效 delta（已乘 realization_rate）
    G_plan: np.ndarray    # 纸面政策（未乘 realization_rate）


def slice_demand(pack: Pack, base: CalibratedBase, p: dict[str, float], active_cards) -> SliceDemand:
    """M1 切片需求：NX 按份额、G 随 policy.gov_spending 卡阶跃、C 为基线残差（固定）。
    基线（无卡）满足 C + G + NX = Y0（逐行业）。
    `implementation.realization_rate`（η^impl）只作用于政策增量，默认 1 保持旧行为；
    与配给实现率 ξ_j 是两回事：前者在执行前，后者在供给配给时。"""
    delta_g = 0.0
    realization = 1.0
    for card in active_cards:
        if getattr(card, "type", None) == "policy.gov_spending":
            delta_g = float(card.delta_gdp_share)
            impl = getattr(card, "implementation", None)
            realization = 1.0 if impl is None else float(impl.realization_rate)
    delta_g_eff = delta_g * realization
    g_share_eff = float(p["g_share"]) + delta_g_eff
    if g_share_eff < 0:
        raise ValueError("G would be negative: g_share + delta_g < 0")
    Y_pot = float(np.sum(base.Y0))
    nx_share = np.asarray(pack.data.demand.NX_share, float)
    g_share_vec = np.asarray(pack.data.demand.G_share, float)
    NX = nx_share * base.Y0
    G = g_share_eff * g_share_vec * Y_pot
    G_plan = (float(p["g_share"]) + delta_g) * g_share_vec * Y_pot
    G0 = float(p["g_share"]) * g_share_vec * Y_pot
    C = base.Y0 - nx_share * base.Y0 - G0
    if np.any(C <= 0):
        raise ValueError("slice demand residual C must be positive; check NX_share/G_share/g_share")
    return SliceDemand(C=C, G=G, NX=NX, delta_g=delta_g_eff, G_plan=G_plan)
