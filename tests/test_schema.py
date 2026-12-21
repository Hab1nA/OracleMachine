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


def test_param_frequency_is_required():
    with pytest.raises(ValidationError):
        Param(**{"class": "fixed", "value": 1.0, "source": "test", "source_grade": "C"})


def test_param_rejects_nan_and_inf():
    with pytest.raises(ValidationError):
        Param(**_p(value=float("nan")))
    with pytest.raises(ValidationError):
        Param(**_p(high=float("inf")))
    with pytest.raises(ValidationError):
        Param(**_p(low=float("-inf")))


def test_pack_data_and_demand_reject_nan_inf():
    with pytest.raises(ValidationError):
        PackData(employment=[[float("nan")]], wages=[[1.0]], exposure=[[0.5]],
                 capital_C=[1.0], demand=PackDemand(NX_share=[0.05], G_share=[1.0]))
    with pytest.raises(ValidationError):
        PackDemand(NX_share=[float("nan")], G_share=[1.0])
    with pytest.raises(ValidationError):
        PackDemand(NX_share=[0.05], G_share=[float("nan")])


def test_card_rejects_nan_inf():
    from socsim.schema import GovSpendingCard
    with pytest.raises(ValidationError):
        GovSpendingCard(type="policy.gov_spending", delta_gdp_share=float("nan"), start_year=2025)
    with pytest.raises(ValidationError):
        GovSpendingCard(type="policy.gov_spending", delta_gdp_share=float("inf"), start_year=2025)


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


def test_all_15_card_types_parse():
    from socsim.schema import Scenario
    cases = [
        {"type": "tech.ai_progress", "cost_decline_annual": 0.1, "start_year": 2025},
        {"type": "tech.exposure", "set": 0.5, "start_year": 2025},
        {"type": "tech.new_tasks", "annual_expansion": 0.05, "start_year": 2025},
        {"type": "tech.complementarity", "kappa": 0.5, "start_year": 2025},
        {"type": "policy.ubi", "amount_monthly_real": 100.0, "start_year": 2025},
        {"type": "policy.robot_tax", "rate": 0.1, "start_year": 2025},
        {"type": "policy.retraining", "annual_gdp_share": 0.01, "duration_quarters": 4,
         "distance_cut": 0.1, "match_gain": 0.5, "start_year": 2025},
        {"type": "policy.workweek_cap", "max_weekly_hours": 40.0, "start_year": 2025},
        {"type": "policy.minimum_wage", "monthly_real": 2000.0, "start_year": 2025},
        {"type": "policy.income_tax", "multiplier": 1.1, "start_year": 2025},
        {"type": "policy.consumption_tax", "delta_rate": 0.01, "start_year": 2025},
        {"type": "policy.unemployment_benefit", "replacement_rate": 0.5, "coverage": 0.8,
         "start_year": 2025},
        {"type": "policy.gov_spending", "delta_gdp_share": 0.02, "start_year": 2025},
        {"type": "policy.financing", "mode": "deficit", "instrument": "income_tax", "start_year": 2025},
        {"type": "policy.capital_redistribution", "share_equal": 0.5, "start_year": 2025},
    ]
    expected = [
        "AiProgressCard", "ExposureCard", "NewTasksCard", "ComplementarityCard", "UbiCard",
        "RobotTaxCard", "RetrainingCard", "WorkweekCapCard", "MinimumWageCard", "IncomeTaxCard",
        "ConsumptionTaxCard", "UnemploymentBenefitCard", "GovSpendingCard", "FinancingCard",
        "CapitalRedistributionCard",
    ]
    assert len(cases) == 15
    for card, cls_name in zip(cases, expected):
        sc = Scenario(name="x", pack="p", horizon={"start_year": 2025, "years": 1}, cards=[card])
        assert type(sc.cards[0]).__name__ == cls_name, card["type"]
