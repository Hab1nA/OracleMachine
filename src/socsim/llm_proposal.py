"""LLM 提案生成器：只产出经校验的 ModelProposal，不执行、不合并。"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from socsim.proposal import ModelProposal, validate_proposal
from socsim.replay import INDICATORS
from socsim.schema import IMPLEMENTED_CARDS, Pack


class LLMConfigError(ValueError):
    """缺少 LLM 连接配置。"""


class LLMRequestError(RuntimeError):
    """LLM HTTP 请求或响应结构错误。"""


_FENCE_RE = re.compile(r"```[ \t]*(?:ya?ml|json)?[ \t]*\r?\n?(.*?)```",
                       re.DOTALL | re.IGNORECASE)


def _schema_example(pack: Pack, kind: str, target: str) -> str:
    sample: dict[str, Any] = {
        "id": "p-001",
        "pack": pack.meta.name,
        "kind": kind,
        "target": target,
        "summary": "一句话说明提案内容",
        "evidence": [{"source": "来源", "source_grade": "B", "note": "补充说明"}],
        "proposed_change": {"value": 1.0},
        "expected_effect": "预期对模型输出的影响",
        "test_plan": "如何用确定性测试验证",
        "status": "proposed",
    }
    return yaml.safe_dump(sample, allow_unicode=True, sort_keys=False).strip()


def build_prompt(pack: Pack, kind: str, target: str, context_text: str) -> str:
    """构造要求模型输出严格 YAML/JSON 的 prompt。"""
    param_lines: list[str] = []
    for name in sorted(pack.params):
        p = pack.params[name]
        bounds = ""
        if p.low is not None and p.high is not None:
            bounds = f", low={p.low}, high={p.high}"
        param_lines.append(f"- {name}: class={p.cls.value}, value={p.value}{bounds}")
    params_block = "\n".join(param_lines) if param_lines else "- （无参数）"
    cards = ", ".join(sorted(IMPLEMENTED_CARDS))
    indicators = ", ".join(sorted(INDICATORS))

    example = _schema_example(pack, kind, target)
    return f"""你是 socsim 的模型提案生成器。只输出一个符合 ModelProposal schema 的 YAML 映射（也接受 JSON），不要输出解释文字或额外 Markdown。

当前请求：
- pack: {pack.meta.name}
- kind: {kind}
- target: {target}

当前 pack 参数（parameter 目标必须从下列名称中选择）：
{params_block}

已实现卡片（card 目标只能从下列类型中选择）：
{cards}

观测指标（observation 目标必须从下列名称中选择）：
{indicators}

输出字段要求（不得增加额外字段）：
- id: 唯一提案 ID（非空字符串）
- pack: 必须等于 {pack.meta.name}
- kind: 必须等于 {kind}
- target: 必须等于 {target}
- summary: 提案摘要（非空字符串）
- evidence: 至少一条证据，每项含 source、source_grade（A/B/C）、note
- proposed_change: 非空映射，描述具体修改
- expected_effect: 预期影响（非空字符串）
- test_plan: 验证计划（非空字符串）
- status: proposed / accepted / rejected，默认 proposed

schema 示例（YAML）：
```yaml
{example}
```

上下文/观测数据：
{context_text or "（无）"}
"""


def _candidate_payloads(text: str) -> list[str]:
    candidates: list[str] = []
    for m in _FENCE_RE.finditer(text):
        block = m.group(1).strip()
        if block:
            candidates.append(block)
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1].strip())
    # 去重但保持顺序
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def parse_proposal_response(text: str) -> ModelProposal:
    """从模型回复中提取 YAML/JSON（支持 ```yaml 代码块）并做 pydantic 校验。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty LLM response")

    yaml_err: Exception | None = None
    schema_err: ValidationError | None = None
    for candidate in _candidate_payloads(text):
        try:
            raw = yaml.safe_load(candidate)
        except yaml.YAMLError as e:
            yaml_err = e
            continue
        if not isinstance(raw, dict):
            yaml_err = ValueError(f"proposal YAML/JSON must be a mapping, got {type(raw).__name__}")
            continue
        try:
            return ModelProposal.model_validate(raw)
        except ValidationError as e:
            schema_err = e
            continue
    if schema_err is not None:
        raise ValueError(f"proposal schema error: {schema_err}") from schema_err
    if yaml_err is not None:
        raise ValueError(f"invalid proposal YAML/JSON: {yaml_err}") from yaml_err
    raise ValueError("cannot extract proposal YAML/JSON from LLM response")


def call_llm(prompt: str, *, api_base: str | None = None, api_key: str | None = None,
             model: str | None = None, timeout: int = 30) -> str:
    """调用 OpenAI-compatible /chat/completions；无内置网络默认值。"""
    base = (api_base if api_base is not None else os.environ.get("SOCSIM_LLM_BASE", "")).strip()
    key = (api_key if api_key is not None else os.environ.get("SOCSIM_LLM_KEY", "")).strip()
    mdl = (model if model is not None else os.environ.get("SOCSIM_LLM_MODEL", "")).strip()
    missing: list[str] = []
    if not base:
        missing.append("api_base (SOCSIM_LLM_BASE)")
    if not key:
        missing.append("api_key (SOCSIM_LLM_KEY)")
    if not mdl:
        missing.append("model (SOCSIM_LLM_MODEL)")
    if missing:
        raise LLMConfigError("missing LLM config: " + ", ".join(missing))

    url = base.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": mdl,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise LLMRequestError(f"LLM HTTP {e.code}: {detail or e.reason}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMRequestError(f"LLM request failed: {e}") from e

    try:
        raw = resp.read().decode("utf-8")
    finally:
        close = getattr(resp, "close", None)
        if callable(close):
            close()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LLMRequestError(f"LLM response is not valid JSON: {e}") from e
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMRequestError(f"unexpected LLM response shape: {data!r}") from e
    if not isinstance(content, str) or not content.strip():
        raise LLMRequestError("LLM returned empty content")
    return content


def draft_proposal(pack: Pack, kind: str, target: str, context_text: str,
                   **kwargs: Any) -> ModelProposal:
    """build_prompt → call_llm → parse → validate_proposal；无效即抛 ValueError。"""
    prompt = build_prompt(pack, kind, target, context_text)
    text = call_llm(prompt, **kwargs)
    proposal = parse_proposal_response(text)
    errs = validate_proposal(proposal, pack)
    if proposal.kind != kind:
        errs.append(f"proposal.kind={proposal.kind!r} 与请求 kind={kind!r} 不一致")
    if proposal.target != target:
        errs.append(f"proposal.target={proposal.target!r} 与请求 target={target!r} 不一致")
    if errs:
        raise ValueError("proposal validation failed: " + "; ".join(errs))
    return proposal


def write_proposal(proposal: ModelProposal, out_path: str | Path) -> Path:
    """写提案 YAML（中文不转义、保持字段顺序）。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        proposal.model_dump(mode="json"),
        allow_unicode=True,   # 等价于 ensure_ascii=False
        sort_keys=False,
        default_flow_style=False,
    )
    path.write_text(text, encoding="utf-8")
    return path
