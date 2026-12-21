from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import lognorm

IPF_DEV_MAX = 0.05
DECILE_L1_MAX = 0.20
EXPOSURE_COV_MIN = 0.80


def relative_deviation(M: np.ndarray, r: np.ndarray, c: np.ndarray) -> float:
    M = np.asarray(M, float); r = np.asarray(r, float); c = np.asarray(c, float)
    dr = float(np.max(np.abs(M.sum(axis=1) - r) / np.maximum(r, 1e-12)))
    dc = float(np.max(np.abs(M.sum(axis=0) - c) / np.maximum(c, 1e-12)))
    return max(dr, dc)


def ipf(seed: np.ndarray, row_totals, col_totals, tol: float = 1e-9, max_iter: int = 500):
    M = np.asarray(seed, float).copy()
    r = np.asarray(row_totals, float); c = np.asarray(col_totals, float)
    if M.shape != (len(r), len(c)):
        raise ValueError("seed shape must be (len(row_totals), len(col_totals))")
    if np.any(M < 0) or np.any(r < 0) or np.any(c < 0):
        raise ValueError("negative entries not allowed")
    if abs(float(r.sum()) - float(c.sum())) > 1e-8 * max(1.0, float(r.sum())):
        raise ValueError("row and column totals must match")
    if np.any(M.sum(axis=1) == 0) and np.any(r > 0):
        raise ValueError("zero seed row with positive row total")
    if np.any(M.sum(axis=0) == 0) and np.any(c > 0):
        raise ValueError("zero seed column with positive column total")
    dev = math.inf
    for it in range(1, max_iter + 1):
        rs = M.sum(axis=1)
        M *= np.where(rs > 0, r / np.where(rs > 0, rs, 1.0), 0.0)[:, None]
        cs = M.sum(axis=0)
        M *= np.where(cs > 0, c / np.where(cs > 0, cs, 1.0), 0.0)[None, :]
        dev = relative_deviation(M, r, c)
        if dev < tol:
            return M, {"iterations": it, "max_rel_dev": float(dev)}
    raise RuntimeError(f"IPF did not converge in {max_iter} iterations (max_rel_dev={dev:.3e})")


def _quintile_shares_from_lognormal(mu: float, s: float) -> np.ndarray:
    edges = lognorm.ppf([0.2, 0.4, 0.6, 0.8], s=s, scale=math.exp(mu))
    F1 = lognorm.cdf(edges, s=s, scale=math.exp(mu + s * s))
    return np.diff(np.concatenate([[0.0], F1, [1.0]]))


def decile_shares_from_quintiles(quintile_shares: list[float]):
    """以对数正态分布拟合五等分份额，返回 (10 等分份额, 对五等分的 L1 误差)。"""
    q = np.asarray(quintile_shares, float)
    if q.shape != (5,) or np.any(q <= 0):
        raise ValueError("need 5 positive quintile shares")
    q = q / q.sum()

    def loss(x):
        mu, s = float(x[0]), float(x[1])
        if not (0.05 < s < 3.0):
            return 1e6
        return float(np.sum(np.abs(_quintile_shares_from_lognormal(mu, s) - q)))

    res = minimize(loss, x0=[0.0, 0.8], method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    mu, s = float(res.x[0]), float(res.x[1])
    edges = lognorm.ppf(np.arange(1, 10) / 10.0, s=s, scale=math.exp(mu))
    F10 = lognorm.cdf(edges, s=s, scale=math.exp(mu + s * s))
    shares10 = np.diff(np.concatenate([[0.0], F10, [1.0]]))
    err = float(np.sum(np.abs(_quintile_shares_from_lognormal(mu, s) - q)))
    return shares10, err


def exposure_coverage(mapping: dict[str, float | None]) -> float:
    if not mapping:
        return 0.0
    mapped = sum(1 for v in mapping.values() if v is not None)
    return mapped / len(mapping)


def acceptance_report(ipf_dev: float, decile_err: float, exposure_cov: float) -> dict[str, dict]:
    return {
        "ipf": {"value": ipf_dev, "threshold": IPF_DEV_MAX, "pass": ipf_dev < IPF_DEV_MAX},
        "deciles": {"value": decile_err, "threshold": DECILE_L1_MAX, "pass": decile_err < DECILE_L1_MAX},
        "exposure": {"value": exposure_cov, "threshold": EXPOSURE_COV_MIN, "pass": exposure_cov >= EXPOSURE_COV_MIN},
    }
