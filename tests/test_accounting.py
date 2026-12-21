import numpy as np
from socsim.accounting import Check, InvariantViolation, assert_checks, rel_residual, slice_checks


def _good_q():
    return {
        "Y": np.array([7.0, 20.0]), "Yact": np.array([7.0, 20.0]),
        "Yd": np.array([10.0, 20.0]), "u": np.array([1.0, 1.0]),
        "xi": np.array([0.7, 1.0]), "ED": np.array([3.0, 0.0]),
        "Cr": np.array([5.6, 15.0]), "Gr": np.array([0.7, 2.0]), "NXr": np.array([0.7, 3.0]),
        "W": np.array([4.0, 12.0]), "GOS": np.array([3.0, 8.0]), "T_A": np.zeros(2),
    }


def test_rel_residual():
    assert rel_residual(1.0, 1.0 + 1e-9) < 1e-8
    assert rel_residual(100.0, 101.0) == 1.0 / 101.0


def test_slice_checks_pass_on_good_q():
    checks = slice_checks(_good_q())
    assert {c.code for c in checks} == {"I3", "I4", "I10", "I12"}
    assert all(c.ok for c in checks)


def test_slice_checks_detect_break():
    q = _good_q(); q["Cr"] = q["Cr"].copy(); q["Cr"][0] += 0.5
    checks = slice_checks(q)
    bad = [c.code for c in checks if not c.ok]
    assert "I4" in bad
    try:
        assert_checks(checks, quarter=3)
    except InvariantViolation as e:
        assert e.quarter == 3 and "I4" in str(e)
    else:
        raise AssertionError("expected InvariantViolation")


def test_slice_checks_reject_non_finite_inputs():
    for key in ("u", "xi", "ED"):
        q = _good_q()
        q[key] = q[key].copy()
        q[key][0] = np.nan
        checks = slice_checks(q)
        assert len(checks) == 4
        assert all(not c.ok for c in checks), key
        try:
            assert_checks(checks, quarter=2)
        except InvariantViolation as e:
            assert e.quarter == 2
        else:
            raise AssertionError(f"expected InvariantViolation for NaN in {key}")
    assert all(c.ok for c in slice_checks(_good_q()))
