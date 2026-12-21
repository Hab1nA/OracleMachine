from __future__ import annotations
import numpy as np
from socsim.runner import RunResult, run_slice
from socsim.schema import Pack, Scenario


def slice_metrics(res: RunResult) -> dict[str, float]:
    Y = np.asarray(res.series["Y"]); Yd = np.asarray(res.series["Yd"]); ED = np.asarray(res.series["ED"])
    Yact = np.asarray(res.series["Yact"]); Yd_sum = np.maximum(Yd.sum(axis=1), 1e-12)
    return {
        "y_total_end": float(Y[-1].sum()),
        "y_act_total_end": float(Yact[-1].sum()),
        "ed_share_mean": float((ED.sum(axis=1) / Yd_sum).mean()),
    }


def run_ablation(pack: Pack, scenario: Scenario, channel: str = "substitution") -> dict[str, dict[str, float]]:
    """按 spec §4.6：T = M(CF) − M(基准)；A_k = M(CF) − M(CF 且通道 k 中性化)；I = T − A_k。"""
    cf = run_slice(pack, scenario, ablation=None)
    ab = run_slice(pack, scenario, ablation=channel)
    base_sc = scenario.model_copy(update={"cards": []})
    b0 = run_slice(pack, base_sc, ablation=None)
    m_cf, m_ab, m_0 = slice_metrics(cf), slice_metrics(ab), slice_metrics(b0)
    out: dict[str, dict[str, float]] = {}
    for k in m_cf:
        T = m_cf[k] - m_0[k]
        A = m_cf[k] - m_ab[k]
        out[k] = {"T": float(T), "A_k": float(A), "I": float(T - A)}
    return out
