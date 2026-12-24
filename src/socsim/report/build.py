from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape
from socsim.runner import RunResult

_HERE = Path(__file__).resolve().parent


def headline(res: RunResult) -> dict[str, float]:
    Y = np.asarray(res.series["Y"]); Yd = np.asarray(res.series["Yd"]); ED = np.asarray(res.series["ED"])
    if "Y_total" in res.series:
        # M2.5 二元经济：总产出（正式 + 小农）作为 GDP 口径
        Yt = np.asarray(res.series["Y_total"], float)
        y0 = float(Yt[0].sum() if Yt.ndim > 1 else Yt[0])
        y1 = float(Yt[-1].sum() if Yt.ndim > 1 else Yt[-1])
    else:
        y0, y1 = float(Y[0].sum()), float(Y[-1].sum())
    out = {
        "y_total_0": y0,
        "y_total_end": y1,
        "ed_share_mean": float((ED.sum(axis=1) / np.maximum(Yd.sum(axis=1), 1e-12)).mean()),
        "u_mean": float(np.asarray(res.series["u"]).mean()),
    }
    if "unemployment_rate" in res.series:
        out["unemployment_rate_mean"] = float(np.asarray(res.series["unemployment_rate"])[:, 0].mean())
    return out


def _theory_section(res: RunResult) -> dict:
    resolved = res.meta.get("resolved_config") or {}
    pack = resolved.get("pack") or {}
    meta = pack.get("meta") or {}
    params = pack.get("params") or {}
    vc = [
        {"name": k, "value": v.get("value"), "source_grade": v.get("source_grade")}
        for k, v in params.items() if v.get("value_choice")
    ]
    Y = np.asarray(res.series["Y"], float)
    W = np.asarray(res.series["W"], float)
    GOS = np.asarray(res.series["GOS"], float)
    H = np.asarray(res.series.get("H", np.empty((len(Y), 0))), float)
    return {
        "commitment": meta.get("theory_commitment"),
        "value_choice_params": vc,
        "accounts": {
            "labor_share_end": float(W[-1].sum() / Y[-1].sum()),
            "capital_share_end": float(GOS[-1].sum() / Y[-1].sum()),
            "labor_hours_end_wan": float(H[-1].sum()) if H.size else None,
        },
        "definitions": (
            "capital_share = GOS/Y 是国民账户口径的资本收入份额，不是剥削率；"
            "价值—价格转形、剩余价值率 s/v、阶级/所有权拆分待 IO 价格与所有权数据（theory v0.2）。"
        ),
        "scope_note": (
            "theory v0.1：劳动时间账 H=13×h_base×ΣL（万小时/季）、劳动/资本收入份额、"
            "theory_commitment 与 value_choice 标签；M2 运行另含 theory v0.2 劳动价值/阶级所有权代理账。"
        ),
        "v02": res.meta.get("theory_v02"),
    }


def build_report(res: RunResult, out_dir: Path, replay=None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hl = headline(res)
    replay_payload = replay.to_dict() if hasattr(replay, "to_dict") else replay
    payload = {
        "meta": {"scenario_name": res.scenario_name, "pack_name": res.pack_name,
                 "config_hash": res.meta["config_hash"], "n_quarters": len(res.quarters),
                 "ablation": res.meta.get("ablation")},
        "headline": hl,
        "theory": _theory_section(res),
        "replay": replay_payload,
        "series": {k: np.asarray(v).tolist() for k, v in res.series.items()},
    }
    env = Environment(loader=FileSystemLoader(str(_HERE)), autoescape=select_autoescape(["html", "j2"]))
    tpl = env.get_template("template.html.j2")
    # 数据绑定的季度表示（全部季度）
    show_keys = ("Y", "Yd", "Yact", "ED", "u", "xi")
    cols = [f"{k}_{j}" for k in show_keys for j in range(np.asarray(res.series["Y"]).shape[1])]
    rows = []
    for idx, q in enumerate(res.quarters):
        vals = []
        for k in show_keys:
            arr = np.asarray(res.series[k])
            vals.extend(float(x) for x in arr[idx])
        # 用属性对象而非 dict：Jinja 的 row.values 会优先解析到 dict.values 方法
        rows.append(SimpleNamespace(quarter=q, values=vals))
    # JSON-in-script 转义：阻断 </script> 且避免 JSON 内出现 `<script` 序列（\u003c 解码后为 `<`）
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/").replace("<", "\\u003c")
    html = tpl.render(meta=payload["meta"], headline=hl, theory=payload["theory"],
                      replay=payload["replay"], series_cols=cols, series_rows=rows,
                      payload_json=payload_json)
    out = out_dir / "report.html"
    out.write_text(html, encoding="utf-8")
    return out
