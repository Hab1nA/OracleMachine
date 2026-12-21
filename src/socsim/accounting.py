from __future__ import annotations
from dataclasses import dataclass
import numpy as np

REL_TOL = 1e-8


@dataclass(frozen=True)
class Check:
    code: str
    residual: float
    tol: float = REL_TOL

    @property
    def ok(self) -> bool:
        return self.residual <= self.tol


class InvariantViolation(RuntimeError):
    def __init__(self, checks: list[Check], quarter: int):
        self.checks = list(checks)
        self.quarter = int(quarter)
        bad = [c for c in self.checks if not c.ok]
        super().__init__(f"quarter {quarter}: " + ", ".join(f"{c.code}={c.residual:.3e}" for c in bad))


def rel_residual(lhs: float, rhs: float) -> float:
    denom = max(1.0, abs(float(lhs)), abs(float(rhs)))
    return abs(float(lhs) - float(rhs)) / denom


def _max_rel(lhs: np.ndarray, rhs: np.ndarray) -> float:
    lhs = np.asarray(lhs, float); rhs = np.asarray(rhs, float)
    denom = np.maximum(1.0, np.maximum(np.abs(lhs), np.abs(rhs)))
    return float(np.max(np.abs(lhs - rhs) / denom))


def slice_checks(q: dict[str, np.ndarray]) -> list[Check]:
    """M1 切片最少恒等式：I3、I4、I10、I12。"""
    Y, Yact, Yd = (np.asarray(q[k], float) for k in ("Y", "Yact", "Yd"))
    u, xi, ED = (np.asarray(q[k], float) for k in ("u", "xi", "ED"))
    Cr, Gr, NXr = (np.asarray(q[k], float) for k in ("Cr", "Gr", "NXr"))
    W, GOS, T_A = (np.asarray(q[k], float) for k in ("W", "GOS", "T_A"))

    arrays = (Y, Yact, Yd, u, xi, ED, Cr, Gr, NXr, W, GOS, T_A)
    if not all(np.all(np.isfinite(a)) for a in arrays):
        return [Check(code, float("inf")) for code in ("I3", "I4", "I10", "I12")]

    checks: list[Check] = []
    # I3: p_i Y_i = W_i + GOS_i + T^A_i（切片 p=1）
    checks.append(Check("I3", _max_rel(Y, W + GOS + T_A)))
    # I4: Y = Σ p_i Y_i = C_p + I + G + NX（切片 I=0；已实现分项）
    checks.append(Check("I4", rel_residual(float(Y.sum()), float(Cr.sum() + Gr.sum() + NXr.sum()))))
    # I10: Y = min(Yd, Yact)；(Y, Yact) 定义一致；ED = max(0, Yd − Yact)；实现分项之和 = Y
    r10 = max(
        _max_rel(Y, np.minimum(Yd, Yact)),
        _max_rel(ED, np.maximum(0.0, Yd - Yact)),
        _max_rel(Y, Cr + Gr + NXr),
        _max_rel(u, np.where(Yact > 0, Y / np.where(Yact > 0, Yact, 1.0), 0.0)),
    )
    checks.append(Check("I10", r10))
    # I12: 边界
    bound_viol = 0.0
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, -Y))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, u - 1.0))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, -u))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, xi - 1.0))))
    bound_viol = max(bound_viol, float(np.max(np.maximum(0.0, -xi))))
    checks.append(Check("I12", bound_viol))
    return checks


def assert_checks(checks: list[Check], quarter: int) -> None:
    if any(not c.ok for c in checks):
        raise InvariantViolation(checks, quarter)
