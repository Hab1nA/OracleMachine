"""理论 v0.2：劳动价值（IO 劳动时间）与阶级/所有权收入账。

所有计算都基于 M2 结果系列与 pack 的 C 级占位数据（io/ownership），只做
透明的会计式推导，不宣称是官方价值量或剥削率估计。
"""
from __future__ import annotations
import numpy as np
from socsim.schema import Pack


def compute_theory_accounts(pack: Pack, series: dict) -> dict:
    d = pack.data
    if d.io is None or d.ownership is None:
        return {"available": False,
                "reason": "pack 缺少 io / ownership 数据（理论 v0.2 需要）"}
    Y = np.asarray(series["Y"], float)[-1]
    p = np.asarray(series["p"], float)[-1]
    W = np.asarray(series["W"], float)[-1]
    GOS = np.asarray(series["GOS"], float)[-1]
    Cr = np.asarray(series["Cr"], float)[-1]
    L_ind = np.asarray(series["L_ind"], float)[-1] if "L_ind" in series else np.asarray(pack.data.employment, float).sum(axis=1)
    H_ind = np.asarray(series["H_ind"], float)[-1] if "H_ind" in series else 13.0 * float(pack.params["h_base"].value) * L_ind
    ni = len(pack.industries)
    A = np.asarray(d.io.A, float)
    l_dir = H_ind / np.maximum(Y, 1e-12)            # 直接劳动系数（万小时/亿元）
    M = np.eye(ni) - A.T
    try:
        v_raw = np.linalg.solve(M, l_dir)
    except np.linalg.LinAlgError:
        v_raw = np.linalg.pinv(M) @ l_dir
    v_raw = np.maximum(v_raw, 0.0)
    H_total = float(H_ind.sum())
    denom = float(np.dot(v_raw, Y))
    scale = H_total / denom if denom > 1e-12 else 1.0
    v = v_raw * scale                                   # 归一化：Σ v_i Y_i = 总劳动时间 H
    necessary_total = float(np.dot(v, Cr))              # 工资品消费内含劳动时间（总量代理）
    surplus_total = H_total - necessary_total
    exploitation_rate = (surplus_total / necessary_total) if necessary_total > 1e-12 else None
    E_tot = float(L_ind.sum())
    labor_value_power_per_worker = necessary_total / E_tot if E_tot > 1e-12 else None
    own = d.ownership
    own_state = np.asarray(own.state, float)
    own_priv = np.asarray(own.private, float)
    own_for = np.asarray(own.foreign, float)
    gos_pos = np.maximum(GOS, 0.0)                      # 资本收入归属性（负 GOS 记为 0，另报原值）
    capital_state = float(np.sum(gos_pos * own_state))
    capital_private = float(np.sum(gos_pos * own_priv))
    capital_foreign = float(np.sum(gos_pos * own_for))
    value_added = float(np.dot(p, Y)) if "p" in series else float(Y.sum())
    return {
        "available": True,
        "final_quarter": True,
        "labor_hours_total": H_total,
        "necessary_labor_time": necessary_total,
        "surplus_labor_time": surplus_total,
        "exploitation_rate": exploitation_rate,
        "labor_value_power_per_worker": labor_value_power_per_worker,
        "labor_values": [float(x) for x in v],
        "price_value_ratio": [float(x) for x in (p / np.maximum(v, 1e-12))],
        "labor_income": float(W.sum()),
        "capital_income": float(GOS.sum()),
        "capital_income_by_ownership": {
            "state": capital_state, "private": capital_private, "foreign": capital_foreign,
        },
        "value_added": value_added,
        "ownership_shares": {"state": float(np.mean(own_state)),
                             "private": float(np.mean(own_priv)),
                             "foreign": float(np.mean(own_for))},
        "definitions": (
            "labor_values = (I−A^T)^{-1}·l，归一化使 Σv_i Y_i = H_total；"
            "necessary_labor_time = v·C_real（工资品消费代理）；"
            "exploitation_rate = (H − necessary)/necessary；"
            "capital_income_by_ownership 为 GOS 按 pack ownership 份额的归属性拆分。"
        ),
        "caveats": (
            "io.A/ownership 为 C 级占位先验，不是官方投入产出表或所有权统计；"
            "C_real 包含全部居民消费（非仅工资品）；劳动价值/转形为会计代理，不代表货币价格。"
        ),
    }
