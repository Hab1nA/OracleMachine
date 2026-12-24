from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import ValidationError
from socsim.schema import (ALL_CARDS, FIXED_M2, FIXED_SLICE, FREE_PARAMS,
                           IMPLEMENTED_CARDS, Pack, Scenario)


class ScenarioValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def annual_to_quarter_rate(x: float) -> float:
    return (1.0 + x) ** 0.25 - 1.0


def annual_to_quarter_amount(x: float) -> float:
    return x / 4.0


def monthly_to_quarter_amount(x: float) -> float:
    return x * 3.0


def find_pack_path(packs_dir: Path, name: str) -> Path:
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"invalid pack name: {name!r}")
    return Path(packs_dir) / name / "pack.yaml"


def _load_yaml_mapping(path: Path, what: str):
    text = Path(path).read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"{what} YAML must be a mapping: {path}")
    if not all(isinstance(k, str) for k in raw):
        raise ValueError(f"{what} YAML top-level keys must be strings: {path}")
    return raw


def load_pack(path: Path) -> Pack:
    try:
        raw = _load_yaml_mapping(path, "pack")
        return Pack.model_validate(raw)
    except ValidationError as e:
        raise ValueError(f"pack schema error in {path}: {e}") from e


def validate_pack(pack: Pack) -> None:
    errs: list[str] = []
    d = pack.data
    has_m2_data = any(getattr(d, name) is not None for name in
                      ("consumption", "investment", "tax", "deciles", "demography",
                       "skill_distance", "markup", "industry_growth", "io", "ownership",
                       "realism"))
    is_m2 = pack.meta.schema_version >= 2 or has_m2_data
    allowed = set(FREE_PARAMS) | set(FIXED_SLICE) | (set(FIXED_M2) if is_m2 else set())
    unknown = sorted(set(pack.params) - allowed)
    if unknown:
        errs.append(f"unknown params: {unknown}")
    free = sorted(n for n, p in pack.params.items() if p.cls.value == "free")
    if free != sorted(FREE_PARAMS):
        missing = sorted(set(FREE_PARAMS) - set(free))
        extra = sorted(set(free) - set(FREE_PARAMS))
        errs.append(f"free registry mismatch: missing={missing} extra={extra}")
    for name in FIXED_SLICE:
        p = pack.params.get(name)
        if p is None:
            errs.append(f"missing required fixed slice param: {name}")
        elif p.cls.value != "fixed":
            errs.append(f"param {name} must be class=fixed")
    if is_m2:
        for name in FIXED_M2:
            p = pack.params.get(name)
            if p is None:
                errs.append(f"missing required fixed M2 param: {name}")
            elif p.cls.value != "fixed":
                errs.append(f"param {name} must be class=fixed")
        missing_blocks = [name for name in
                          ("consumption", "investment", "tax", "deciles", "demography",
                           "skill_distance", "markup", "industry_growth", "io", "ownership")
                          if getattr(d, name) is None]
        if missing_blocks:
            errs.append(f"schema_version>=2 requires M2 data blocks: missing={missing_blocks}")
    for name in FREE_PARAMS:
        p = pack.params.get(name)
        if p is not None and (p.low is None or p.high is None):
            errs.append(f"free param {name} needs low/high")

    def _val(name: str) -> float | None:
        p = pack.params.get(name)
        return None if p is None else p.value

    ai_share_0 = _val("ai_share_0")
    if ai_share_0 is not None and not (0.0 < ai_share_0 < 1.0):
        errs.append(f"ai_share_0 must satisfy 0 < ai_share_0 < 1, got {ai_share_0}")
    q_A0 = _val("q_A0")
    if q_A0 is not None and not (q_A0 > 0.0):
        errs.append(f"q_A0 must be > 0, got {q_A0}")
    theta0 = _val("theta0")
    if theta0 is not None and not (theta0 > 0.0):
        errs.append(f"theta0 must be > 0, got {theta0}")
    r = _val("r"); delta_A = _val("delta_A"); delta_C = _val("delta_C")
    if r is not None and delta_A is not None and not (r + delta_A > 0.0):
        errs.append(f"r + delta_A must be > 0, got {r + delta_A}")
    if delta_A is not None and delta_A < 0.0:
        errs.append(f"delta_A must be >= 0, got {delta_A}")
    if delta_C is not None and delta_C < 0.0:
        errs.append(f"delta_C must be >= 0, got {delta_C}")
    h_base = _val("h_base")
    if h_base is not None and h_base <= 0.0:
        errs.append(f"h_base must be > 0, got {h_base}")
    u_ref = _val("u_ref")
    if u_ref is not None and not (0.0 <= u_ref < 1.0):
        errs.append(f"u_ref must be in [0, 1), got {u_ref}")
    for name in ("s_max", "elig_share", "cov_ub_0", "rep_0", "g_nonrigid_share", "pension_cuttable_share"):
        v = _val(name)
        if v is not None and not (0.0 <= v <= 1.0):
            errs.append(f"{name} must be in [0, 1], got {v}")
    for name in ("B0_over_Y",):
        v = _val(name)
        if v is not None and v < 0:
            errs.append(f"{name} must be >= 0, got {v}")
    for name in ("theta_adult",):
        v = _val(name)
        if v is not None and not (0.0 < v <= 1.0):
            errs.append(f"{name} must be in (0, 1], got {v}")
    if errs:
        raise ValueError("pack validation failed: " + "; ".join(errs))


def load_scenario(path: Path) -> Scenario:
    try:
        raw = _load_yaml_mapping(path, "scenario")
        return Scenario.model_validate(raw)
    except ValidationError as e:
        raise ScenarioValidationError([f"scenario schema error: {e}"]) from e
    except ValueError as e:
        raise ScenarioValidationError([str(e)]) from e


def validate_scenario(scenario: Scenario, pack: Pack, engine: str = "slice") -> list[str]:
    """校验场景；错误一次性收集后 raise ScenarioValidationError；返回 warnings。
    engine='slice' 仅允许 policy.gov_spending；engine='meso' 允许全部 15 类卡。"""
    errs: list[str] = []
    warns: list[str] = []
    allowed_cards = IMPLEMENTED_CARDS if engine == "slice" else ALL_CARDS
    if scenario.pack != pack.meta.name:
        errs.append(f"scenario.pack={scenario.pack!r} does not match pack.meta.name={pack.meta.name!r}")
    start = scenario.horizon.start_year
    end = start + scenario.horizon.years
    if scenario.horizon.years > 20:
        warns.append(f"horizon {scenario.horizon.years} years > 20: 中心标定以 60 季为视界（spec §4.4.6）")
    t_w_max = max(pack.data.tax.t_w) if pack.data.tax is not None else 0.0

    def _check_cards(cards, where: str) -> None:
        for k, c in enumerate(cards):
            ctype = getattr(c, "type", "?")
            if ctype not in allowed_cards:
                errs.append(f"{where}.cards[{k}] type={ctype} 未实现（{engine} 引擎不支持）")
            if pack.data.realism is not None and ctype in (
                    "policy.financing", "policy.retraining", "tech.ai_progress",
                    "tech.complementarity", "tech.exposure", "tech.new_tasks",
                    "policy.robot_tax"):
                errs.append(
                    f"{where}.cards[{k}] type={ctype} 未被 M2.5–M2.7 现实主义层接线"
                    "（1922 包无 AI/机器人/任务束冲击语义）；请使用 M2 引擎（非 realism pack）或移除该卡")
            if engine == "meso":
                if ctype == "policy.income_tax" and t_w_max * float(c.multiplier) > 1.0 + 1e-9:
                    errs.append(f"{where}.cards[{k}] policy.income_tax multiplier={c.multiplier} 使 t_w 超过 1（max t_w={t_w_max}）")
                if ctype == "tech.ai_progress":
                    if getattr(c, "cost_decline_annual", 0.0) == 0.0 and getattr(c, "capability_growth_annual", 0.0) == 0.0:
                        errs.append(f"{where}.cards[{k}] 至少给 cost_decline_annual / capability_growth_annual 之一")
            sy = getattr(c, "start_year", None)
            if sy is not None and not (start <= sy < end):
                errs.append(f"{where}.cards[{k}] start_year={sy} 超出 horizon [{start}, {end})")
            impl = getattr(c, "implementation", None)
            if sy is not None and impl is not None and start <= sy < end:
                effective_q = (sy - start) * 4 + int(impl.lag_quarters)
                if effective_q >= scenario.horizon.years * 4:
                    warns.append(f"{where}.cards[{k}] 含 lag_quarters={impl.lag_quarters} 后超出 horizon，不会生效")
            ind = getattr(c, "industry", None)
            if ind is not None and ind not in pack.industries:
                errs.append(f"{where}.cards[{k}] industry={ind!r} 不在 pack.industries")
            occ = getattr(c, "occupation", None)
            if occ is not None and occ not in pack.occupations:
                errs.append(f"{where}.cards[{k}] occupation={occ!r} 不在 pack.occupations")
            inds = getattr(c, "industries", None)
            if inds:
                for name in inds:
                    if name not in pack.industries:
                        errs.append(f"{where}.cards[{k}] industries 含未知行业 {name!r}")

    _check_cards(scenario.cards, "scenario")
    for j, cf in enumerate(scenario.counterfactuals):
        _check_cards(cf.cards, f"scenario.counterfactuals[{j}]")
    if scenario.counterfactuals:
        errs.append("scenario.counterfactuals 未实现（M6 前仅支持 cards）")
    if errs:
        raise ScenarioValidationError(errs)
    return warns
