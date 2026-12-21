import time
import pytest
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
