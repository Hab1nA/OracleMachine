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
    return {
        "y_total_0": float(Y[0].sum()),
        "y_total_end": float(Y[-1].sum()),
        "ed_share_mean": float((ED.sum(axis=1) / np.maximum(Yd.sum(axis=1), 1e-12)).mean()),
        "u_mean": float(np.asarray(res.series["u"]).mean()),
    }


def build_report(res: RunResult, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hl = headline(res)
    payload = {
        "meta": {"scenario_name": res.scenario_name, "pack_name": res.pack_name,
                 "config_hash": res.meta["config_hash"], "n_quarters": len(res.quarters),
                 "ablation": res.meta.get("ablation")},
        "headline": hl,
        "series": {k: np.asarray(v).tolist() for k, v in res.series.items()},
    }
    env = Environment(loader=FileSystemLoader(str(_HERE)), autoescape=select_autoescape(["html", "j2"]))
    tpl = env.get_template("template.html.j2")
    # 数据绑定的季度表示（后 8 季展示）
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
    html = tpl.render(meta=payload["meta"], headline=hl, series_cols=cols, series_rows=rows,
                      payload_json=payload_json)
    out = out_dir / "report.html"
    out.write_text(html, encoding="utf-8")
    return out
