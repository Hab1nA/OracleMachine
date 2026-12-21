import math
import numpy as np
from pathlib import Path
import yaml
from socsim.datafeas import (ipf, relative_deviation, decile_shares_from_quintiles,
                             exposure_coverage, acceptance_report)


def test_ipf_reproduces_margins():
    seed = np.array([[1.0, 2.0], [3.0, 4.0]])
    r = np.array([30.0, 70.0]); c = np.array([40.0, 60.0])
    M, info = ipf(seed, r, c)
    assert info["max_rel_dev"] < 1e-8
    assert relative_deviation(M, r, c) < 1e-8
    assert np.allclose(M.sum(axis=1), r, rtol=1e-8) and np.allclose(M.sum(axis=0), c, rtol=1e-8)


def test_ipf_converges_in_multiple_iterations():
    M, info = ipf(np.array([[1., 2.], [3., 4.]]), np.array([30., 70.]), np.array([50., 50.]))
    assert info["iterations"] >= 2 and info["max_rel_dev"] < 1e-8


def test_ipf_rejects_mismatched_totals():
    try:
        ipf(np.ones((2, 2)), np.array([1.0, 1.0]), np.array([1.0, 2.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_ipf_allows_structural_zero_row_and_column():
    # Zero seed row paired with zero row total is a valid structural zero.
    M, info = ipf(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0.0, 2.0]), np.array([1.0, 1.0]))
    assert info["max_rel_dev"] < 1e-8
    assert np.allclose(M.sum(axis=1), [0.0, 2.0], rtol=1e-8)
    assert np.allclose(M.sum(axis=0), [1.0, 1.0], rtol=1e-8)
    assert np.allclose(M, [[0.0, 0.0], [1.0, 1.0]], rtol=1e-8)
    # Zero seed column paired with zero column total is equally valid.
    M2, info2 = ipf(np.array([[0.0, 1.0], [0.0, 1.0]]), np.array([1.0, 1.0]), np.array([0.0, 2.0]))
    assert info2["max_rel_dev"] < 1e-8
    assert np.allclose(M2.sum(axis=1), [1.0, 1.0], rtol=1e-8)
    assert np.allclose(M2.sum(axis=0), [0.0, 2.0], rtol=1e-8)
    assert np.allclose(M2, [[0.0, 1.0], [0.0, 1.0]], rtol=1e-8)


def test_ipf_rejects_zero_seed_row_with_positive_total():
    try:
        ipf(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    except ValueError as e:
        assert "zero seed row" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_ipf_fixture_margins_under_threshold():
    fx = yaml.safe_load(Path("packs/china_coarse/fixtures/employment_margins.yaml").read_text(encoding="utf-8"))
    M, info = ipf(np.array(fx["seed"]), np.array(fx["industry_margin"]), np.array(fx["occupation_margin"]))
    assert info["max_rel_dev"] < 0.05
    assert M.shape == (3, 6)


def test_deciles_sum_to_one():
    d, err = decile_shares_from_quintiles([0.05, 0.10, 0.15, 0.22, 0.48])
    assert d.shape == (10,)
    assert abs(d.sum() - 1.0) < 1e-9
    assert np.all(d > 0)
    assert d[0] < d[-1]
    assert err < 0.20


def test_decile_recovery_on_synthetic_lognormal():
    from scipy.stats import lognorm
    s, mu = 0.8, 0.0
    edges5 = lognorm.ppf([0.2, 0.4, 0.6, 0.8], s=s, scale=math.exp(mu))
    F5 = lognorm.cdf(edges5, s=s, scale=math.exp(mu + s * s))
    q = np.diff(np.concatenate([[0.0], F5, [1.0]]))
    d, err = decile_shares_from_quintiles(list(q))
    assert err < 0.01
    assert abs(d.sum() - 1.0) < 1e-9


def test_exposure_coverage_and_acceptance():
    mp = {"a": 0.2, "b": 0.5, "c": None, "d": 0.4, "e": 0.3}
    assert abs(exposure_coverage(mp) - 0.8) < 1e-12
    rep = acceptance_report(ipf_dev=0.03, decile_err=0.10, exposure_cov=0.85)
    assert rep["ipf"]["pass"] and rep["deciles"]["pass"] and rep["exposure"]["pass"]
    rep2 = acceptance_report(ipf_dev=0.06, decile_err=0.10, exposure_cov=0.85)
    assert not rep2["ipf"]["pass"]
