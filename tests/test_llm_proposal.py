import importlib.util
import json
import urllib.request
from pathlib import Path

import pytest
import yaml

from socsim import llm_proposal
from socsim.llm_proposal import (LLMRequestError, build_prompt, call_llm,
                                 draft_proposal, parse_proposal_response, write_proposal)
from socsim.pack import load_pack
from socsim.proposal import load_proposal

ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / "packs"
MINI_PACK = PACKS / "mini_slice" / "pack.yaml"
SCRIPT = ROOT / "scripts" / "propose_with_llm.py"


@pytest.fixture()
def pk():
    return load_pack(MINI_PACK)


def _proposal_dict(**kw):
    d = {
        "id": "p-001",
        "pack": "mini_slice",
        "kind": "parameter",
        "target": "sigma",
        "summary": "调高 sigma",
        "evidence": [{"source": "测试来源", "source_grade": "C", "note": "示意"}],
        "proposed_change": {"value": 1.1},
        "expected_effect": "替代弹性提高",
        "test_plan": "重跑切片测试",
        "status": "proposed",
    }
    d.update(kw)
    return d


def _load_script():
    spec = importlib.util.spec_from_file_location("propose_with_llm", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- parse


def test_parse_proposal_response_yaml_fence():
    text = "这是说明文字\n```yaml\n" + yaml.safe_dump(
        _proposal_dict(), allow_unicode=True, sort_keys=False) + "```\n"
    prop = parse_proposal_response(text)
    assert prop.id == "p-001"
    assert prop.kind == "parameter"
    assert prop.target == "sigma"
    assert prop.evidence[0].source_grade == "C"


def test_parse_proposal_response_plain_and_json():
    plain = yaml.safe_dump(_proposal_dict(), allow_unicode=True, sort_keys=False)
    assert parse_proposal_response(plain).id == "p-001"

    as_json = "```json\n" + json.dumps(_proposal_dict(), ensure_ascii=False) + "\n```"
    prop = parse_proposal_response(as_json)
    assert prop.proposed_change == {"value": 1.1}

    # JSON 混在普通文本中
    embedded = "输出如下：\n" + json.dumps(_proposal_dict(), ensure_ascii=False)
    assert parse_proposal_response(embedded).target == "sigma"


def test_parse_proposal_response_invalid_raises():
    with pytest.raises(ValueError, match="empty"):
        parse_proposal_response("   ")
    with pytest.raises(ValueError):
        parse_proposal_response("- a\n- b\n")
    bad_schema = _proposal_dict()
    bad_schema.pop("evidence")
    with pytest.raises(ValueError, match="schema"):
        parse_proposal_response(yaml.safe_dump(bad_schema))
    with pytest.raises(ValueError):
        parse_proposal_response("```yaml\nnot: [valid\n```")


# ---------------------------------------------------------------- prompt


def test_build_prompt_contains_pack_target_and_schema(pk):
    prompt = build_prompt(pk, "parameter", "sigma", "观测上下文-ABC")
    assert "mini_slice" in prompt
    assert "kind: parameter" in prompt
    assert "target: sigma" in prompt
    assert "- sigma:" in prompt
    assert "- rho:" in prompt
    assert "policy.gov_spending" in prompt
    assert "gdp_annual" in prompt
    assert "观测上下文-ABC" in prompt
    for field in ("id", "pack", "kind", "target", "summary", "evidence",
                  "source_grade", "proposed_change", "expected_effect",
                  "test_plan", "status"):
        assert field in prompt


# ---------------------------------------------------------------- call_llm


def test_call_llm_missing_env_raises(monkeypatch):
    for name in ("SOCSIM_LLM_BASE", "SOCSIM_LLM_KEY", "SOCSIM_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="SOCSIM_LLM_BASE"):
        call_llm("hello")
    with pytest.raises(ValueError, match="SOCSIM_LLM_KEY"):
        call_llm("hello", api_base="http://localhost:1234/v1", model="m")
    with pytest.raises(ValueError, match="SOCSIM_LLM_MODEL"):
        call_llm("hello", api_base="http://localhost:1234/v1", api_key="k")


def test_call_llm_uses_urlopen_openai_compatible(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        body = json.dumps({"choices": [{"message": {"content": "模型回复"}}]},
                          ensure_ascii=False)
        return _FakeResponse(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = call_llm("prompt-xyz", api_base="http://localhost:9000/v1",
                   api_key="secret", model="test-model", timeout=7)
    assert out == "模型回复"
    assert captured["url"] == "http://localhost:9000/v1/chat/completions"
    assert captured["timeout"] == 7
    assert captured["headers"]["authorization"] == "Bearer secret"
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["messages"] == [{"role": "user", "content": "prompt-xyz"}]


def test_call_llm_reads_env_when_args_absent(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(json.dumps({"choices": [{"message": {"content": "ok"}}]}))

    monkeypatch.setenv("SOCSIM_LLM_BASE", "http://env-host/v1/")
    monkeypatch.setenv("SOCSIM_LLM_KEY", "env-key")
    monkeypatch.setenv("SOCSIM_LLM_MODEL", "env-model")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert call_llm("p") == "ok"
    assert captured["url"] == "http://env-host/v1/chat/completions"
    assert captured["payload"]["model"] == "env-model"


# ---------------------------------------------------------------- draft / write


def test_draft_proposal_success_with_mock_call_llm(pk, monkeypatch):
    response = "```yaml\n" + yaml.safe_dump(
        _proposal_dict(), allow_unicode=True, sort_keys=False) + "```"
    monkeypatch.setattr(llm_proposal, "call_llm", lambda prompt, **kw: response)
    prop = draft_proposal(pk, "parameter", "sigma", "上下文")
    assert prop.id == "p-001"
    assert prop.target == "sigma"


@pytest.mark.parametrize(
    ("kind", "target"),
    [("parameter", "sigma"), ("card", "policy.gov_spending"),
     ("observation", "gdp_annual")],
)
def test_draft_proposal_accepts_existing_registry_targets(pk, monkeypatch, kind, target):
    response = yaml.safe_dump(
        _proposal_dict(kind=kind, target=target, proposed_change={"value": 1.0}),
        allow_unicode=True)
    monkeypatch.setattr(llm_proposal, "call_llm", lambda prompt, **kw: response)
    prop = draft_proposal(pk, kind, target, "")
    assert prop.kind == kind and prop.target == target


def test_draft_proposal_rejects_invalid_response(pk, monkeypatch):
    monkeypatch.setattr(llm_proposal, "call_llm", lambda prompt, **kw: "不是 YAML")
    with pytest.raises(ValueError):
        draft_proposal(pk, "parameter", "sigma", "上下文")


def test_draft_proposal_rejects_invalid_target(pk, monkeypatch):
    bad = yaml.safe_dump(_proposal_dict(target="bogus_param"), allow_unicode=True)
    monkeypatch.setattr(llm_proposal, "call_llm", lambda prompt, **kw: bad)
    with pytest.raises(ValueError, match="pack.params"):
        draft_proposal(pk, "parameter", "bogus_param", "上下文")

    # LLM 返回了合法目标但与请求目标不一致
    monkeypatch.setattr(
        llm_proposal, "call_llm",
        lambda prompt, **kw: yaml.safe_dump(_proposal_dict(target="sigma")))
    with pytest.raises(ValueError, match="不一致"):
        draft_proposal(pk, "parameter", "bogus_param", "上下文")

    # 未实现卡片
    bad_card = yaml.safe_dump(_proposal_dict(kind="card", target="policy.ubi"),
                              allow_unicode=True)
    monkeypatch.setattr(llm_proposal, "call_llm", lambda prompt, **kw: bad_card)
    with pytest.raises(ValueError, match="已实现卡片"):
        draft_proposal(pk, "card", "policy.ubi", "上下文")


def test_write_proposal_round_trip(tmp_path, pk):
    prop = parse_proposal_response(yaml.safe_dump(
        _proposal_dict(summary="中文摘要", proposed_change={"value": 1.2}),
        allow_unicode=True))
    out = write_proposal(prop, tmp_path / "sub" / "proposal.yaml")
    text = out.read_text(encoding="utf-8")
    assert "中文摘要" in text
    assert text.index("id:") < text.index("pack:") < text.index("kind:")
    loaded = load_proposal(out)
    assert loaded == prop


# ---------------------------------------------------------------- CLI


def test_cli_dry_run_prints_prompt_without_network(tmp_path, capsys, monkeypatch):
    ctx = tmp_path / "context.txt"
    ctx.write_text("观测：gdp_annual 上升", encoding="utf-8")

    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run must not call network")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    mod = _load_script()
    code = mod.main(["mini_slice", "parameter", "sigma",
                     "--context-file", str(ctx), "--dry-run",
                     "--packs-dir", str(PACKS)])
    captured = capsys.readouterr()
    assert code == 0
    assert "mini_slice" in captured.out
    assert "sigma" in captured.out
    assert "proposed_change" in captured.out
    assert "观测：gdp_annual 上升" in captured.out

    # 位置参数形式的 context-file 也可用
    code2 = mod.main(["mini_slice", "card", "policy.gov_spending", str(ctx),
                      "--dry-run", "--packs-dir", str(PACKS)])
    assert code2 == 0
    assert "policy.gov_spending" in capsys.readouterr().out


def test_cli_dry_run_invalid_target_exit_2(tmp_path, capsys):
    ctx = tmp_path / "context.txt"
    ctx.write_text("ctx", encoding="utf-8")
    mod = _load_script()
    code = mod.main(["mini_slice", "parameter", "bogus_param",
                     "--context-file", str(ctx), "--dry-run",
                     "--packs-dir", str(PACKS)])
    assert code == 2
    assert "ERROR:" in capsys.readouterr().err


def test_cli_success_writes_proposal(tmp_path, capsys, monkeypatch):
    ctx = tmp_path / "context.txt"
    ctx.write_text("ctx", encoding="utf-8")
    out = tmp_path / "out" / "proposal.yaml"
    response = "```yaml\n" + yaml.safe_dump(
        _proposal_dict(), allow_unicode=True, sort_keys=False) + "```"
    monkeypatch.setattr(llm_proposal, "call_llm", lambda prompt, **kw: response)
    mod = _load_script()
    code = mod.main(["mini_slice", "parameter", "sigma",
                     "--context-file", str(ctx), "-o", str(out),
                     "--packs-dir", str(PACKS)])
    captured = capsys.readouterr()
    assert code == 0
    assert "OK: proposal p-001" in captured.out
    assert out.exists()
    assert load_proposal(out).id == "p-001"


def test_cli_runtime_and_validation_errors(tmp_path, capsys, monkeypatch):
    ctx = tmp_path / "context.txt"
    ctx.write_text("ctx", encoding="utf-8")
    out = tmp_path / "proposal.yaml"
    mod = _load_script()

    # 缺少 LLM 配置 → 运行时错误 4（不联网）
    for name in ("SOCSIM_LLM_BASE", "SOCSIM_LLM_KEY", "SOCSIM_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    code = mod.main(["mini_slice", "parameter", "sigma",
                     "--context-file", str(ctx), "-o", str(out),
                     "--packs-dir", str(PACKS)])
    assert code == 4
    assert "ERROR:" in capsys.readouterr().err

    # HTTP/请求错误 → 4
    def boom(prompt, **kw):
        raise LLMRequestError("boom")

    monkeypatch.setattr(llm_proposal, "call_llm", boom)
    code = mod.main(["mini_slice", "parameter", "sigma",
                     "--context-file", str(ctx), "-o", str(out),
                     "--packs-dir", str(PACKS)])
    assert code == 4
    assert "boom" in capsys.readouterr().err

    # 模型输出无效提案 → 校验失败 2
    monkeypatch.setattr(llm_proposal, "call_llm", lambda prompt, **kw: "not yaml")
    code = mod.main(["mini_slice", "parameter", "sigma",
                     "--context-file", str(ctx), "-o", str(out),
                     "--packs-dir", str(PACKS)])
    assert code == 2
    assert "ERROR:" in capsys.readouterr().err

    # 非法 pack → 校验失败 2
    code = mod.main(["no_such_pack", "parameter", "sigma",
                     "--context-file", str(ctx), "--dry-run",
                     "--packs-dir", str(PACKS)])
    assert code == 2
    assert "ERROR:" in capsys.readouterr().err

    # 缺少输出路径（非 dry-run）→ 2
    code = mod.main(["mini_slice", "parameter", "sigma",
                     "--context-file", str(ctx), "--packs-dir", str(PACKS)])
    assert code == 2
    assert "ERROR:" in capsys.readouterr().err
