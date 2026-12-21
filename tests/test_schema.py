import pytest
from pydantic import ValidationError
from socsim.schema import Param, Pack, PackMeta, PackData, PackDemand, FREE_PARAMS


def _p(**kw):
    base = dict(**{"class": "free"}, value=1.0, low=0.5, high=2.0, dist="uniform",
                frequency="n/a", source="test", source_grade="C")
    base.update(kw)
    return base


def test_param_requires_source_and_grade():
    with pytest.raises(ValidationError):
        Param(**{"class": "fixed", "value": 1.0, "frequency": "year"})  # 缺 source/source_grade


def test_free_param_cannot_be_fixed_dist():
    with pytest.raises(ValidationError):
        Param(**_p(dist="fixed"))


def test_param_value_inside_bounds():
    with pytest.raises(ValidationError):
        Param(**_p(value=3.0))


def test_free_params_count_is_19():
    assert len(FREE_PARAMS) == 19
    assert len(set(FREE_PARAMS)) == 19


def test_pack_shape_validation():
    from socsim.schema import Param
    params = {name: Param(**_p()) for name in FREE_PARAMS}
    for name in ("delta_C", "delta_A", "r", "theta0", "q_A0", "ai_share_0", "g_share", "theta_growth_annual"):
        params[name] = Param(**{"class": "fixed", "value": 0.01, "frequency": "quarter",
                                "source": "test", "source_grade": "C"})
    with pytest.raises(ValidationError):
        Pack(meta=PackMeta(name="x", version="0"), industries=["a", "b"], occupations=["o1"],
             data=PackData(employment=[[1.0]], wages=[[1.0]], exposure=[[0.1]],
                           capital_C=[1.0, 2.0],
                           demand=PackDemand(NX_share=[0.05, 0.05], G_share=[0.5, 0.5])),
             params=params)  # employment 形状不符
