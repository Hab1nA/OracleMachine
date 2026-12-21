import warnings
import numpy as np
import pytest
from pathlib import Path
from socsim.pack import load_pack
from socsim.cells import Grid, calibrate
from socsim.mechanisms.production import ces, SwitchState, evaluate


@pytest.fixture()
def ctx():
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    g = Grid.from_pack(pk); b = calibrate(pk, g)
    return pk, g, b, {k: v.value for k, v in pk.params.items()}


def test_ces_at_ones_is_one_and_homogeneous():
    w = np.array([0.2, 0.3, 0.5]); x = np.array([1.0, 1.0, 1.0])
    for eta in (0.5, 1.0, 2.0, 5.0):
        assert abs(float(ces(x, w, eta)) - 1.0) < 1e-12
        assert abs(float(ces(2.0 * x, w, eta)) - 2.0) < 1e-12


def test_ces_eta_one_is_geometric_mean_and_continuous():
    w = np.array([0.2, 0.3, 0.5]); x = np.array([1.5, 0.8, 2.2])
    gm = float(np.prod(x ** w))
    assert abs(float(ces(x, w, 1.0)) - gm) < 1e-14
    near = float(ces(x, w, 1.0 + 1e-9))
    assert abs(near - gm) < 1e-7


def test_evaluate_at_base_returns_y0_and_ad0(ctx):
    pk, g, b, p = ctx
    ev = evaluate(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"],
                  np.full(len(g.industries), b.ad0), SwitchState())
    assert np.allclose(ev["Y_act"], b.Y0, rtol=1e-12)
    assert np.allclose(ev["ad"], b.ad0, rtol=1e-10)
    assert np.allclose(ev["A"], 1.0)


def test_evaluate_ablation_switch_substitution_off(ctx):
    pk, g, b, p = ctx
    L = g.L0.copy() * 1.0
    KA = b.KA0 * 3.0
    ad_prev = np.full(len(g.industries), b.ad0 + 0.05)
    on = evaluate(g, b, p, L, b.KC0.copy(), KA, p["theta0"], ad_prev, SwitchState())
    off = evaluate(g, b, p, L, b.KC0.copy(), KA, p["theta0"], ad_prev,
                   SwitchState(substitution=False))
    assert np.all(on["ad"] > b.ad0) and np.all(off["ad"] == 0.0)
    assert np.all(on["Y_act"] > off["Y_act"])       # 替代通道：AI 贡献使产出更高
    assert np.allclose(off["A"], 1.0)               # 关闭替代同时冻结互补项
    assert np.all(on["A"] > 1.0)


def test_complementarity_uses_lagged_ad(ctx):
    pk, g, b, p = ctx
    ad_prev = np.full(len(g.industries), b.ad0 + 0.05)
    ev = evaluate(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"], ad_prev, SwitchState())
    assert np.allclose(ev["A"], np.exp(p["kappa_comp"] * 0.05))
    ev2 = evaluate(g, b, p, g.L0.copy(), b.KC0.copy(), b.KA0.copy(), p["theta0"], ad_prev,
                   SwitchState(complementarity=False))
    assert np.allclose(ev2["A"], 1.0)


def test_base_kkt_conditions_hold(ctx):
    pk, g, b, p = ctx
    ad_prev = np.full(len(g.industries), b.ad0)

    def y_act(L, KC):
        return evaluate(g, b, p, L, KC, b.KA0.copy(), p["theta0"], ad_prev, SwitchState())["Y_act"]

    ni, no = g.L0.shape
    h = 1e-6
    ratios_L = []
    for i in range(ni):
        for o in range(no):
            if not g.mask[i, o]:
                continue
            Lp = g.L0.copy(); Lm = g.L0.copy()
            Lp[i, o] += h * g.L0[i, o]; Lm[i, o] -= h * g.L0[i, o]
            d = (y_act(Lp, b.KC0.copy()) - y_act(Lm, b.KC0.copy())) / (2 * h * g.L0[i, o])
            ratios_L.append(d[i] / g.w0[i, o])
    ratios_L = np.array(ratios_L)
    spread_L = np.max(np.abs(ratios_L / ratios_L.mean() - 1.0))
    assert spread_L < 1e-5

    ratios_K = []
    for i in range(ni):
        hp = np.zeros(ni); hm = np.zeros(ni)
        hp[i] = h * b.KC0[i]; hm[i] = h * b.KC0[i]
        d = (y_act(g.L0.copy(), b.KC0 + hp) - y_act(g.L0.copy(), b.KC0 - hm)) / (2 * h * b.KC0[i])
        ratios_K.append(d[i] / b.r_C)
    ratios_K = np.array(ratios_K)
    assert np.max(np.abs(ratios_K / ratios_K.mean() - 1.0)) < 1e-5
    all_ratios = np.concatenate([ratios_L, ratios_K])
    assert np.max(np.abs(all_ratios / all_ratios.mean() - 1.0)) < 1e-5


def test_substitution_rho_below_one_with_zero_ai_is_finite(ctx):
    pk, g, b, p = ctx
    ad_prev = np.full(len(g.industries), b.ad0)
    KA0 = np.zeros_like(b.KA0)

    p_low = dict(p, rho=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ev = evaluate(g, b, p_low, g.L0.copy(), b.KC0.copy(), KA0, p["theta0"],
                      ad_prev, SwitchState())
    assert np.all(np.isfinite(ev["ad"])) and np.all(ev["ad"] == 0.0)
    assert np.all(np.isfinite(ev["Y_act"]))

    p_high = dict(p, rho=2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ev2 = evaluate(g, b, p_high, g.L0.copy(), b.KC0.copy(), KA0, p["theta0"],
                       ad_prev, SwitchState())
    assert np.all(np.isfinite(ev2["ad"])) and np.all(ev2["ad"] == 0.0)
    assert np.all(np.isfinite(ev2["Y_act"])) and np.all(ev2["Y_act"] > 0)
