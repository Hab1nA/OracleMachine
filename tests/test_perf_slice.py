import time
import numpy as np
from pathlib import Path
from socsim.pack import load_pack, load_scenario
from socsim.runner import run_slice


def test_slice_60_quarters_performance():
    from socsim.schema import Horizon
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    sc = load_scenario(Path("scenarios/examples/01_slice_gov_spending.yaml")).model_copy(
        update={"horizon": Horizon(start_year=2025, years=15)})
    t0 = time.perf_counter()
    res = run_slice(pk, sc)
    dt = time.perf_counter() - t0
    print(f"\n[perf] slice 60 quarters: {dt * 1000:.2f} ms")
    assert len(res.quarters) == 60
    assert dt < 5.0


def test_slice_neutral_baseline_stationary():
    from socsim.schema import Scenario
    pk = load_pack(Path("packs/mini_slice/pack.yaml"))
    params = dict(pk.params)
    params["theta_growth_annual"] = params["theta_growth_annual"].model_copy(update={"value": 0.0})
    pk0 = pk.model_copy(update={"params": params})
    sc = Scenario(name="neutral", pack=pk.meta.name, seed=1,
                  horizon={"start_year": 2025, "years": 15}, cards=[])
    res0 = run_slice(pk0, sc)
    Y = res0.series["Y"]; u = res0.series["u"]; xi = res0.series["xi"]; ED = res0.series["ED"]
    assert np.allclose(Y, Y[0], rtol=1e-9, atol=1e-9)
    assert np.allclose(u, 1.0, atol=1e-9)
    assert np.allclose(xi, 1.0, atol=1e-9)
    assert np.max(ED) <= 1e-12

    res = run_slice(pk, sc)
    for k, arr in res.series.items():
        assert np.all(np.isfinite(arr)), k
    assert np.all(res.series["Yact"][-1] > res.series["Yact"][0])
