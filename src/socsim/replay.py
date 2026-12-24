from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import hashlib
import json
import re
import yaml
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.stats import spearmanr
from socsim.runner import RunResult, run_slice
from socsim.schema import Pack, Scenario


_GRADE = Literal["A", "B", "C"]
_SPLIT = Literal["calibration", "holdout"]
_SUPPORT = Literal["active", "pending"]

# indicator -> (unit, requires_industry, supported_by_m1)
INDICATORS: dict[str, tuple[str, bool, bool]] = {
    "gdp_annual": ("亿元/年", False, True),
    "labor_share": ("share (0-1)", False, True),
    "gov_share": ("share (0-1)", False, True),
    "nx_share": ("share (0-1)", False, True),
    "industry_value_share": ("share (0-1)", True, True),
    "unemployment_rate": ("%", False, True),
}

_PERIOD_RE = re.compile(r"^(\d{4})(?:Q([1-4]))?$")


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    indicator: str = Field(min_length=1)
    period: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_grade: _GRADE
    split: _SPLIT = "calibration"
    model_support: _SUPPORT = "active"
    industry: str | None = None
    note: str = ""


class ObservationSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    pack: str = Field(min_length=1)
    observations: list[Observation] = Field(min_length=1)


def load_observations(path: Path) -> ObservationSet:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"observations YAML must be a mapping: {path}")
    if not all(isinstance(k, str) for k in raw):
        raise ValueError(f"observations YAML top-level keys must be strings: {path}")
    try:
        return ObservationSet.model_validate(raw)
    except ValidationError as e:
        raise ValueError(f"observations schema error in {path}: {e}") from e


def validate_observation_set(obs: ObservationSet, pack: Pack) -> list[str]:
    errs: list[str] = []
    if obs.pack != pack.meta.name:
        errs.append(f"observations.pack={obs.pack!r} does not match pack.meta.name={pack.meta.name!r}")
    seen: set[tuple[str, str, str | None]] = set()
    for k, o in enumerate(obs.observations):
        where = f"observations[{k}]"
        spec = INDICATORS.get(o.indicator)
        if spec is None:
            errs.append(f"{where} indicator={o.indicator!r} 未知")
            continue
        unit, needs_industry, supported = spec
        if not _PERIOD_RE.match(o.period):
            errs.append(f"{where} period={o.period!r} 需为 YYYY 或 YYYYQn")
        if o.unit != unit:
            errs.append(f"{where} unit={o.unit!r} 与指标 {o.indicator} 的单位 {unit!r} 不一致")
        if needs_industry:
            if o.industry is None:
                errs.append(f"{where} indicator={o.indicator} 需要 industry")
            elif o.industry not in pack.industries:
                errs.append(f"{where} industry={o.industry!r} 不在 pack.industries")
        elif o.industry is not None:
            errs.append(f"{where} indicator={o.indicator} 不接受 industry")
        if o.model_support == "active" and not supported:
            errs.append(f"{where} indicator={o.indicator} 当前模型不支持，应标 model_support: pending")
        key = (o.indicator, o.period, o.industry)
        if key in seen:
            errs.append(f"{where} 重复观测 {key}")
        seen.add(key)
    return errs


def observations_hash(obs: ObservationSet) -> str:
    blob = json.dumps(obs.model_dump(mode="json"), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _parse_period(period: str) -> tuple[int, int | None]:
    m = _PERIOD_RE.match(period)
    if m is None:
        raise ValueError(f"invalid period: {period!r}")
    year = int(m.group(1))
    q = int(m.group(2)) - 1 if m.group(2) else None
    return year, q


def _indices_for_period(res: RunResult, period: str) -> list[int]:
    year, q = _parse_period(period)
    out = []
    for i, code in enumerate(res.quarters):
        if q is None:
            if int(code) // 4 == year:
                out.append(i)
        elif int(code) == year * 4 + q:
            out.append(i)
    return out


def _per_quarter_values(res: RunResult, indicator: str, industry: str | None,
                        industries: tuple[str, ...]) -> np.ndarray:
    Y = np.asarray(res.series["Y"], float)
    p = np.asarray(res.series["p"], float) if "p" in res.series else None
    Yv = Y * p if p is not None else Y
    # M2.5（二元经济）用 Y_total（正式市场产出 + 小农产出）作为总 GDP；
    # 旧 M2/M1 无 Y_total，沿用 Σ p_i Y_i。
    has_total = "Y_total" in res.series
    Ytotal = np.asarray(res.series["Y_total"], float)[:, 0] if has_total else Yv.sum(axis=1)
    if indicator == "gdp_annual":
        return Ytotal * 4.0
    if indicator == "labor_share":
        if "labor_share" in res.series:
            return np.asarray(res.series["labor_share"], float)[:, 0]
        W = np.asarray(res.series["W"], float)
        return W.sum(axis=1) / Ytotal
    if indicator == "gov_share":
        Gr = np.asarray(res.series["Gr"], float)
        Grv = Gr * p if p is not None else Gr
        return Grv.sum(axis=1) / Ytotal
    if indicator == "nx_share":
        NXr = np.asarray(res.series["NXr"], float)
        NXv = NXr * p if p is not None else NXr
        return NXv.sum(axis=1) / Ytotal
    if indicator == "industry_value_share":
        j = industries.index(industry)  # validator already checked
        if has_total and "Y_peasant" in res.series:
            ind = Yv.copy()
            if len(industries) > 0:
                ind[:, 0] = ind[:, 0] + np.asarray(res.series["Y_peasant"], float)[:, 0]
            return ind[:, j] / Ytotal
        return Yv[:, j] / Ytotal
    if indicator == "unemployment_rate":
        return np.asarray(res.series["unemployment_rate"], float)[:, 0] * 100.0
    raise ValueError(f"unsupported indicator: {indicator!r}")


def _model_value(res: RunResult, o: Observation, industries: tuple[str, ...]) -> float | None:
    idx = _indices_for_period(res, o.period)
    if not idx:
        return None
    vals = _per_quarter_values(res, o.indicator, o.industry, industries)
    return float(np.mean(vals[idx]))


def _rank_corr_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in rows:
        if r["indicator"] != "industry_value_share" or r["status"] != "compared":
            continue
        groups.setdefault((r["indicator"], r["period"], r["split"]), []).append(r)
    out = []
    for (ind, period, split), rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        obs = np.array([r["value_obs"] for r in rs], float)
        mod = np.array([r["value_model"] for r in rs], float)
        if np.allclose(obs, obs[0]) or np.allclose(mod, mod[0]):
            rho = None
        else:
            rho = float(spearmanr(obs, mod).statistic)
        out.append({"indicator": ind, "period": period, "split": split, "n": len(rs),
                    "rank_corr": rho})
    return out


def _summarize(rows: list[dict], splits: set[str]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for split in sorted(splits):
        rs = [r for r in rows if r["split"] == split]
        compared = [r for r in rs if r["status"] == "compared"]
        rel = [r["rel_error"] for r in compared if r["rel_error"] is not None]
        signs = [r["sign_match"] for r in compared if r["sign_match"] is not None]
        summary[split] = {
            "n_total": len(rs),
            "n_compared": len(compared),
            "n_pending": sum(r["status"] == "pending_model" for r in rs),
            "n_missing_period": sum(r["status"] == "missing_period" for r in rs),
            "mean_rel_error": float(np.mean(rel)) if rel else None,
            "max_rel_error": float(np.max(rel)) if rel else None,
            "sign_match_rate": float(np.mean(signs)) if signs else None,
        }
    return summary


@dataclass
class ReplayResult:
    observation_set_name: str
    scenario_name: str
    pack_name: str
    config_hash: str
    observations_hash: str
    rows: list[dict]
    summary: dict[str, dict]
    rank_corr: list[dict]

    def to_dict(self) -> dict:
        return {
            "observation_set_name": self.observation_set_name,
            "scenario_name": self.scenario_name,
            "pack_name": self.pack_name,
            "config_hash": self.config_hash,
            "observations_hash": self.observations_hash,
            "rows": self.rows,
            "summary": self.summary,
            "rank_corr": self.rank_corr,
        }


def evaluate_replay(res: RunResult, obs: ObservationSet, pack: Pack) -> ReplayResult:
    errs = validate_observation_set(obs, pack)
    if errs:
        raise ValueError("observations validation failed: " + "; ".join(errs))
    industries = tuple(pack.industries)
    rows: list[dict] = []
    for o in obs.observations:
        base = {
            "indicator": o.indicator, "period": o.period, "industry": o.industry,
            "unit": o.unit, "value_obs": float(o.value), "split": o.split,
            "source": o.source, "source_grade": o.source_grade, "note": o.note,
        }
        if o.model_support == "pending" or not INDICATORS[o.indicator][2]:
            rows.append({**base, "value_model": None, "error": None, "abs_error": None,
                         "rel_error": None, "sign_match": None, "status": "pending_model"})
            continue
        if o.indicator == "unemployment_rate" and "unemployment_rate" not in res.series:
            rows.append({**base, "value_model": None, "error": None, "abs_error": None,
                         "rel_error": None, "sign_match": None, "status": "pending_model"})
            continue
        model = _model_value(res, o, industries)
        if model is None:
            rows.append({**base, "value_model": None, "error": None, "abs_error": None,
                         "rel_error": None, "sign_match": None, "status": "missing_period"})
            continue
        signed_err = model - float(o.value)
        rel_err = abs(signed_err) / max(abs(float(o.value)), 1e-12)
        rows.append({
            **base, "value_model": model, "error": signed_err, "abs_error": abs(signed_err),
            "rel_error": rel_err,
            "sign_match": bool((model > 0) == (float(o.value) > 0)),
            "status": "compared",
        })
    splits = {o.split for o in obs.observations}
    return ReplayResult(
        observation_set_name=obs.name,
        scenario_name=res.scenario_name,
        pack_name=res.pack_name,
        config_hash=res.meta["config_hash"],
        observations_hash=observations_hash(obs),
        rows=rows,
        summary=_summarize(rows, splits),
        rank_corr=_rank_corr_rows(rows),
    )


def run_replay(pack: Pack, scenario: Scenario, obs: ObservationSet,
               engine: str = "slice") -> tuple[RunResult, ReplayResult]:
    if engine == "slice":
        res = run_slice(pack, scenario)
    elif engine == "meso":
        from socsim.meso import run_meso
        res = run_meso(pack, scenario)
    else:
        raise ValueError(f"unknown engine: {engine!r}")
    return res, evaluate_replay(res, obs, pack)
