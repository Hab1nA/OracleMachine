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


MESO_CHANNELS: tuple[str, ...] = (
    "substitution", "complementarity", "new_tasks", "consumption_feedback",
    "participation", "matching",
)


def meso_metrics(res: RunResult) -> dict[str, float]:
    Y = np.asarray(res.series["Y"], float); Yd = np.asarray(res.series["Yd"], float)
    ED = np.asarray(res.series["ED"], float); p = np.asarray(res.series["p"], float)
    yy = (Y * p).sum(axis=1)
    return {
        "y_total_end": float(yy[-1]),
        "y_total_0": float(yy[0]),
        "ed_share_mean": float((ED.sum(axis=1) / np.maximum(Yd.sum(axis=1), 1e-12)).mean()),
        "unemployment_end": float(np.asarray(res.series["unemployment_rate"])[-1, 0]),
        "labor_share_end": float(np.asarray(res.series["labor_share"])[-1, 0]),
        "deficit_to_gdp_end": float(np.asarray(res.series["deficit_to_gdp"])[-1, 0]),
    }


def run_ablation_meso(pack, scenario, channels: tuple[str, ...] = MESO_CHANNELS,
                      metrics_fn=meso_metrics) -> dict:
    """M2 消融：T=M(CF)-M(基准无卡)；A_k=M(CF)-M(CF 且通道 k 中性化)；I=T-ΣA_k。"""
    from socsim.meso import run_meso
    cf = run_meso(pack, scenario)
    base_sc = scenario.model_copy(update={"cards": []})
    b0 = run_meso(pack, base_sc)
    m_cf, m_0 = metrics_fn(cf), metrics_fn(b0)
    m_ab = {}
    for ch in channels:
        ab = run_meso(pack, scenario, ablation={ch})
        m_ab[ch] = metrics_fn(ab)
    out: dict[str, dict] = {}
    for k in m_cf:
        T = float(m_cf[k] - m_0[k])
        A = {ch: float(m_cf[k] - m_ab[ch][k]) for ch in channels}
        I = float(T - sum(A.values()))
        denom = sum(abs(v) for v in A.values()) + abs(I) + max(1e-9 * abs(m_0[k]), 1e-9)
        out[k] = {"T": T, "A_k": A, "I": I, "interaction_share": float(abs(I) / denom)}
    return out


def _shapley_from_values(value_fn, channels: tuple[str, ...], metrics: list[str]) -> dict:
    from itertools import combinations
    from math import factorial
    n = len(channels)
    cache: dict[frozenset, dict[str, float]] = {}

    def v(S: frozenset) -> dict[str, float]:
        if S not in cache:
            cache[S] = value_fn(S)
        return cache[S]

    empty = v(frozenset())
    full = v(frozenset(channels))
    phi: dict[str, dict[str, float]] = {ch: {m: 0.0 for m in metrics} for ch in channels}
    for ch in channels:
        others = [c for c in channels if c != ch]
        for r in range(len(others) + 1):
            coef = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S_tup in combinations(others, r):
                S = frozenset(S_tup)
                va = v(S)
                vb = v(S | {ch})
                for m in metrics:
                    phi[ch][m] += coef * (vb[m] - va[m])
    V = {m: float(-sum(phi[ch][m] for ch in channels)) for m in metrics}
    return {"phi": phi, "V": V, "v_empty": empty, "v_all": full,
            "sum_phi": {m: float(sum(phi[ch][m] for ch in channels)) for m in metrics}}


def shapley_meso(pack, scenario, channels: tuple[str, ...] = MESO_CHANNELS,
                 metrics_fn=meso_metrics) -> dict:
    """按 spec §4.6 对给定通道子集计算 Shapley（v(S)=M(CF 且 S 中通道中性化)）。"""
    from socsim.meso import run_meso
    metrics = list(metrics_fn(run_meso(pack, scenario)).keys())

    def value_fn(S: frozenset) -> dict[str, float]:
        return metrics_fn(run_meso(pack, scenario, ablation=set(S)))

    return _shapley_from_values(value_fn, tuple(channels), metrics)
