from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import ValidationError
from socsim.schema import FREE_PARAMS, FIXED_SLICE, IMPLEMENTED_CARDS, Pack, Scenario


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
    return Path(packs_dir) / name / "pack.yaml"


def load_pack(path: Path) -> Pack:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        return Pack(**raw)
    except ValidationError as e:
        raise ValueError(f"pack schema error in {path}: {e}") from e


def validate_pack(pack: Pack) -> None:
    errs: list[str] = []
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
    for name in FREE_PARAMS:
        p = pack.params.get(name)
        if p is not None and (p.low is None or p.high is None):
            errs.append(f"free param {name} needs low/high")
    if errs:
        raise ValueError("pack validation failed: " + "; ".join(errs))


def load_scenario(path: Path) -> Scenario:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        return Scenario(**raw)
    except ValidationError as e:
        raise ScenarioValidationError([f"scenario schema error: {e}"]) from e


def validate_scenario(scenario: Scenario, pack: Pack) -> list[str]:
    """校验场景；错误一次性收集后 raise ScenarioValidationError；返回 warnings。"""
    errs: list[str] = []
    warns: list[str] = []
    if scenario.pack != pack.meta.name:
        errs.append(f"scenario.pack={scenario.pack!r} does not match pack.meta.name={pack.meta.name!r}")
    start = scenario.horizon.start_year
    end = start + scenario.horizon.years
    if scenario.horizon.years > 20:
        warns.append(f"horizon {scenario.horizon.years} years > 20: 中心标定以 60 季为视界（spec §4.4.6）")

    def _check_cards(cards, where: str) -> None:
        for k, c in enumerate(cards):
            ctype = getattr(c, "type", "?")
            if ctype not in IMPLEMENTED_CARDS:
                errs.append(f"{where}.cards[{k}] type={ctype} 未实现（M6 前仅支持 policy.gov_spending）")
            sy = getattr(c, "start_year", None)
            if sy is not None and not (start <= sy <= end):
                errs.append(f"{where}.cards[{k}] start_year={sy} 超出 horizon [{start}, {end}]")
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
    if errs:
        raise ScenarioValidationError(errs)
    return warns
