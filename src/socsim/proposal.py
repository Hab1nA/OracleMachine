from __future__ import annotations
from pathlib import Path
from typing import Any, Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from socsim.replay import INDICATORS
from socsim.schema import IMPLEMENTED_CARDS, Pack


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=1)
    source_grade: Literal["A", "B", "C"]
    note: str = ""


class ModelProposal(BaseModel):
    """LLM/人工提案的受校验载体；不执行、不自动合并。"""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    pack: str = Field(min_length=1)
    kind: Literal["parameter", "card", "mechanism", "ontology", "observation"]
    target: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)
    proposed_change: dict[str, Any]
    expected_effect: str = Field(min_length=1)
    test_plan: str = Field(min_length=1)
    status: Literal["proposed", "accepted", "rejected"] = "proposed"

    @model_validator(mode="after")
    def _nonempty_change(self) -> "ModelProposal":
        if not self.proposed_change:
            raise ValueError("proposed_change must not be empty")
        return self


def load_proposal(path: Path) -> ModelProposal:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"proposal YAML must be a mapping: {path}")
    if not all(isinstance(k, str) for k in raw):
        raise ValueError(f"proposal YAML top-level keys must be strings: {path}")
    try:
        return ModelProposal.model_validate(raw)
    except ValidationError as e:
        raise ValueError(f"proposal schema error in {path}: {e}") from e


def validate_proposal(proposal: ModelProposal, pack: Pack) -> list[str]:
    errs: list[str] = []
    if proposal.pack != pack.meta.name:
        errs.append(f"proposal.pack={proposal.pack!r} does not match pack.meta.name={pack.meta.name!r}")
    if proposal.kind == "parameter" and proposal.target not in pack.params:
        errs.append(f"target parameter {proposal.target!r} 不在 pack.params")
    if proposal.kind == "card" and proposal.target not in IMPLEMENTED_CARDS:
        errs.append(f"target card {proposal.target!r} 不是当前已实现卡片 {sorted(IMPLEMENTED_CARDS)}")
    if proposal.kind == "observation" and proposal.target not in INDICATORS:
        errs.append(f"target observation indicator {proposal.target!r} 未知")
    return errs
