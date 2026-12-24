"""构建 packs/ussr_1922/pack.yaml —— 1922 年苏联建国时世界环境（粗颗粒历史锚点包）。

基准年 1922（苏联成立年）。数据为粗颗粒 / C 级历史占位先验：
- Maddison Project Database 2020：Former USSR 1922 GDP per capita = 974（2011 int$）
- 1920/1926 苏联人口普查与 1926 年第一次全苏普查（1926: 147,027,915；城市 26,314,114）
- 1922 年人口取约 141,000,000（1920–1926 趋势插值，C/B 级）
- 就业与行业/职业结构：1920 年代苏联农业占主导的近似先验（C 级）
所有非官方数值均以 pack 参数/数据 C 级记录；详见 packs/ussr_1922/SOURCES.md。
"""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import yaml

from socsim.datafeas import ipf
from socsim.schema import FIXED_M2, FIXED_SLICE, FREE_PARAMS as _FREE_NAMES, N_DECILES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "packs" / "ussr_1922" / "pack.yaml"

INDUSTRIES = [
    "农业与林业",
    "采矿与燃料",
    "金属加工与机械",
    "轻工业（纺织/食品等）",
    "建筑业",
    "交通运输与通信",
    "商业与餐饮",
    "金融与行政",
    "教育卫生文化",
    "其他服务与公共管理",
]
OCCUPATIONS = [
    "党政与经济管理负责人",
    "工程技术与科研人员",
    "教育文化工作者",
    "医疗卫生人员",
    "金融法律与行政职员",
    "办事与文秘人员",
    "商业与销售人员",
    "生活服务与安保人员",
    "农业劳动者",
    "产业工人（采矿/金属/机械）",
    "其他产业/运输/建筑工人",
    "其他",
]

# ---- 1922 年宏观锚点（粗颗粒；来源见 SOURCES.md）
GDP_PC_1922 = 974.0                 # 2011 int$ / 人 / 年（Maddison 2020，Former USSR）
POP_1922 = 141_000_000.0            # 人（1920–1926 趋势插值，C/B）
POP_16PLUS = 82_000_000.0           # 16+ 人口粗估（万人单位：8,200 万）
EMPLOYED_1922 = 60_000_000.0        # 就业人数粗估（6,000 万）
GDP_1922 = GDP_PC_1922 * POP_1922 / 1e8   # 亿元（2011 int$）/年
Y0_TOTAL_Q = GDP_1922 / 4.0               # 亿元/季

IND_VA_SHARE = np.array([0.50, 0.05, 0.05, 0.08, 0.02, 0.05, 0.07, 0.04, 0.06, 0.08])
IND_EMP_SHARE = np.array([0.75, 0.015, 0.025, 0.04, 0.015, 0.03, 0.04, 0.025, 0.03, 0.03])
OCC_EMP_SHARE = np.array([0.015, 0.015, 0.015, 0.008, 0.02, 0.022, 0.035, 0.03, 0.70, 0.06, 0.06, 0.02])
IND_WAGE_MULT = np.array([0.65, 1.45, 1.55, 1.00, 1.15, 1.25, 0.90, 1.50, 1.15, 0.95])
OCC_PREMIUM = np.array([2.20, 1.80, 1.30, 1.30, 1.10, 1.20, 1.00, 0.90, 0.85, 0.80, 0.95, 0.80])
AFFINITY = np.array([
    [0.4, 0.2, 0.2, 0.1, 0.3, 0.4, 0.3, 0.3, 25.0, 0.8, 1.2, 0.5],
    [0.8, 1.0, 0.2, 0.2, 0.5, 0.6, 0.2, 0.3, 0.2, 12.0, 2.0, 0.5],
    [0.8, 3.0, 0.3, 0.2, 0.6, 0.8, 0.2, 0.3, 0.2, 15.0, 1.5, 0.5],
    [0.8, 0.8, 0.2, 0.2, 0.5, 0.7, 1.5, 1.5, 0.5, 8.0, 1.5, 0.6],
    [0.8, 1.5, 0.2, 0.2, 0.5, 0.6, 0.2, 0.3, 0.2, 8.0, 12.0, 0.5],
    [0.8, 1.2, 0.2, 0.2, 0.6, 0.8, 0.3, 0.4, 0.2, 6.0, 10.0, 0.6],
    [1.0, 0.8, 0.3, 0.3, 2.0, 1.5, 12.0, 1.5, 0.3, 0.6, 1.0, 0.8],
    [3.0, 1.0, 0.3, 0.4, 10.0, 8.0, 1.0, 1.0, 0.3, 0.3, 0.5, 0.8],
    [1.5, 2.0, 12.0, 4.0, 1.5, 2.0, 0.5, 0.5, 0.3, 0.3, 0.5, 0.8],
    [1.5, 0.8, 0.3, 0.5, 1.0, 2.0, 2.0, 10.0, 1.5, 1.5, 2.0, 2.5],
], dtype=float)


def _graded(value: float, frequency: str, source: str, grade: str = "C", value_choice: bool = False) -> dict:
    d = {"class": "fixed", "value": value, "low": value, "high": value, "dist": "fixed",
         "frequency": frequency, "source": source, "source_grade": grade}
    if value_choice:
        d["value_choice"] = True
    return d


def build() -> dict:
    ni, no = len(INDUSTRIES), len(OCCUPATIONS)
    p = {
        # 19 free params: reuse standard literature priors from the existing pack definition
    }
    # 直接读现有 china_coarse pack 的 free 参数字典（同源文献先验），避免重复硬编码
    china = yaml.safe_load((ROOT / "packs" / "china_coarse" / "pack.yaml").read_text(encoding="utf-8"))
    for name in _FREE_NAMES:
        p[name] = dict(china["params"][name])

    # 固定标量（9 + 24 M2）
    y0_total = float(Y0_TOTAL_Q)
    u_ref = 0.05
    lfpr_base = (EMPLOYED_1922 / 1e4) / ((1.0 - u_ref) * (POP_16PLUS / 1e4))
    fixed = {
        "delta_C": _graded(0.0147, "quarter", "资本折旧率≈6%/年（C 级占位）", "C"),
        "delta_A": _graded(0.0378, "quarter", "AI/设备资本折旧率≈16%/年（1922 年无 AI；C 级占位）", "C"),
        "r": _graded(0.005, "quarter", "实际利率≈2%/年（C 级占位）", "C"),
        "theta0": _graded(1.0, "n/a", "基期技术能力指数（归一）", "C"),
        "q_A0": _graded(1.0, "n/a", "基期 AI 资本价格（归一；1922 年不存在 AI，仅占位）", "C"),
        "ai_share_0": _graded(0.002, "n/a", "1922 年无 AI 资本；取极小占位 0.2%（C 级）", "C"),
        "g_share": _graded(0.12, "n/a", "政府消费/GDP≈12%（1922 年苏维埃预算粗估，C 级占位）", "C", True),
        "theta_growth_annual": _graded(0.02, "year", "基期技术增长 2%/年（1922 年 NEP 恢复期粗估，C 级）", "C"),
        "h_base": _graded(48.0, "n/a", "8 小时工作制 ≈48 小时/周（1922 年苏联劳动法先例，C 级）", "C", True),
        "u_ref": _graded(u_ref, "n/a", "自然失业率参考 5%（C 级占位）", "C"),
        "g_w": _graded(0.005, "quarter", "工资常模季度增速 0.5%/季（C 级占位）", "C", True),
        "g_pop_annual": _graded(0.015, "year", "16+ 人口年增速 1.5%（战后恢复期粗估，C 级）", "C"),
        "q_A_decline_annual": _graded(0.0, "year", "AI 资本价格年下降率默认 0", "C"),
        "s_bar": _graded(0.05, "n/a", "平均储蓄率 5%（C 级占位）", "C", True),
        "ret": _graded(0.5, "n/a", "留存率 50%（C 级占位）", "C", True),
        "nx_share": _graded(0.0, "n/a", "净出口/GDP≈0（1922 年外贸萎缩，C 级闭合近似）", "C", True),
        "B0_over_Y": _graded(0.2, "n/a", "初始政府债务/GDP 0.2（C 级占位）", "C", True),
        "alpha_m": _graded(0.5, "n/a", "匹配弹性 0.5（C 级占位）", "C"),
        "lambda_LF": _graded(0.25, "quarter", "劳动参与调整速度 0.25/季（C 级占位）", "C"),
        "s_max": _graded(0.08, "quarter", "季度最大解雇比例 8%（C 级占位）", "C"),
        "kappa_s_E": _graded(0.15, "n/a", "在职搜索份额 0.15（C 级占位）", "C"),
        "kappa_s_I": _graded(0.05, "n/a", "非活动搜索份额 0.05（C 级占位）", "C"),
        "kappa_up": _graded(0.5, "quarter", "工资上调调整速度 0.5（C 级占位）", "C"),
        "b_ubi": _graded(0.0, "n/a", "无 UBI（1922 年）", "C"),
        "g_nonrigid_share": _graded(0.4, "n/a", "可压缩政府购买份额 0.4（C 级占位）", "C"),
        "pension_cuttable_share": _graded(0.5, "n/a", "可压缩养老金份额 0.5（C 级占位）", "C"),
        "cost_per_participant_quarter": _graded(0.5, "quarter", "再培训人均成本 0.5 万国际元/季（C 级占位）", "C"),
        "theta_adult": _graded(0.92, "n/a", "18+/16+ 人口比 0.92（1920 年代年龄结构粗估，C 级）", "C"),
        "pen_t": _graded(0.005, "quarter", "人均养老金 0.005 万国际元/季（1922 年低覆盖，C 级占位）", "C"),
        "elig_share": _graded(0.10, "n/a", "养老金领取资格人口份额 0.10（C 级占位）", "C"),
        "cov_ub_0": _graded(0.20, "n/a", "失业保险基线覆盖率 0.20（C 级占位）", "C"),
        "rep_0": _graded(0.30, "n/a", "失业保险基线替代率 0.30（C 级占位）", "C"),
        "w_min_0": _graded(0.005, "quarter", "最低工资基线 0.005 万国际元/季（C 级占位）", "C"),
    }
    for name in list(fixed):
        if name not in set(FIXED_SLICE) | set(FIXED_M2):
            raise ValueError(name)
    params = {k: dict(v) for k, v in p.items()}
    params.update(fixed)

    # 就业矩阵：行业与职业边际 + 亲和先验 -> IPF
    emp_total = EMPLOYED_1922 / 1e4  # 万人
    ind_m = IND_EMP_SHARE / IND_EMP_SHARE.sum() * emp_total
    occ_m = OCC_EMP_SHARE / OCC_EMP_SHARE.sum() * emp_total
    seed = np.outer(ind_m, occ_m) * AFFINITY
    seed = np.maximum(seed, 1e-6 * seed.max())
    L, ipf_info = ipf(seed, ind_m, occ_m, tol=1e-10, max_iter=4000)

    # Y0 行业价值 = 增加值份额 × 季度 GDP
    va = IND_VA_SHARE / IND_VA_SHARE.sum()
    Y0 = va * Y0_TOTAL_Q

    # 工资矩阵：行业相对工资 × 职业溢价 -> 归一化使总工资=劳动份额×GDP
    w_ind = IND_WAGE_MULT * np.average(IND_WAGE_MULT, weights=IND_EMP_SHARE)
    w_raw = (w_ind[:, None] * OCC_PREMIUM[None, :])
    row_mean = (w_raw * L).sum(axis=1) / np.maximum(L.sum(axis=1), 1e-12)
    w_norm = w_raw / row_mean[:, None] * 0.0286   # 基准平均工资（C 级占位：约 0.0286 万国际元/季）
    raw_bill = float((w_norm * L).sum())
    target_bill = 0.50 * Y0.sum()                  # 劳动份额锚 50%（C 级历史粗估）
    scale = target_bill / raw_bill
    w = w_norm * scale

    x = np.full((ni, no), 0.02)                    # 1922 年无 AI 暴露（取 schema 下限）
    r_C = fixed["r"]["value"] + fixed["delta_C"]["value"]
    ai0 = fixed["ai_share_0"]["value"]
    wL = w * L
    we = wL * x
    V_E = we.sum(axis=1)
    V_A = ai0 / (1.0 - ai0) * V_E
    V_Z = wL.sum(axis=1) + V_A
    KC0 = (Y0 - V_Z) / r_C
    if np.any(KC0 <= 0):
        raise ValueError("negative KC0; check wage scale/Y0")
    labor_share = float((w * L).sum() / Y0.sum())

    # C0 基期消费残差（扣更新投资），用于 LES 默认数据
    G_share = va.copy()
    g_share = fixed["g_share"]["value"]
    G0 = g_share * G_share * Y0.sum()
    Dinv0 = fixed["delta_C"]["value"] * KC0 + fixed["delta_A"]["value"] * fixed["q_A0"]["value"] * (V_A / ((fixed["r"]["value"] + fixed["delta_A"]["value"]) * fixed["q_A0"]["value"]))
    C0 = Y0 - G0 - Dinv0
    if np.any(C0 <= 0):
        raise ValueError("negative C0")
    beta = C0 / C0.sum()
    gamma = 0.03 * C0
    omega_CPI = C0 / C0.sum()
    tw = [0.35 * ((d - 0.5) / 10.0) ** 2 for d in range(1, N_DECILES + 1)]
    dec = {
        "sigma_W": [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.11, 0.13, 0.16, 0.21],
        "sigma_adult": [0.1] * 10,
        "sigma_pen": [0.04, 0.05, 0.07, 0.08, 0.10, 0.11, 0.13, 0.14, 0.14, 0.14],
        "sigma_ub": [0.15, 0.14, 0.13, 0.12, 0.11, 0.10, 0.08, 0.07, 0.06, 0.04],
        "omega_K": [0.0, 0.0, 0.01, 0.01, 0.02, 0.03, 0.05, 0.08, 0.15, 0.65],
        "omega_B": [0.0, 0.0, 0.0, 0.01, 0.01, 0.02, 0.04, 0.07, 0.20, 0.65],
        "g_s": [0.5, 0.6111, 0.7222, 0.8333, 0.9444, 1.0556, 1.1667, 1.2778, 1.3889, 1.5],
    }
    skill_distance = [[abs(a - b) / (no - 1) for b in range(no)] for a in range(no)]
    A_io = [[0.2 * float(va[i]) for _ in range(ni)] for i in range(ni)]
    data = {
        "employment": np.round(L, 3).tolist(),
        "wages": np.round(w, 5).tolist(),
        "exposure": np.round(x, 4).tolist(),
        "capital_C": np.round(KC0, 2).tolist(),
        "demand": {
            "NX_share": [0.0] * ni,
            "G_share": [round(float(v), 8) for v in G_share],
        },
        "consumption": {"beta": [round(float(v), 8) for v in beta],
                        "gamma": [round(float(v), 6) for v in gamma]},
        "investment": {"B_I": [[1.0 if i == j else 0.0 for j in range(ni)] for i in range(ni)]},
        "tax": {"t_w": [round(float(v), 8) for v in tw],
                "omega_CPI": [round(float(v), 8) for v in omega_CPI],
                "tau_c": [0.0] * ni},
        "deciles": dec,
        "demography": {"pop_0": POP_16PLUS / 1e4, "pop_growth_annual": fixed["g_pop_annual"]["value"],
                       "lfpr_base": round(lfpr_base, 8),
                       "nlf_band": [0.18, 0.15, 0.14, 0.12, 0.13, 0.28],
                       "sigma_I_age": [0.30, 0.25, 0.20, 0.15, 0.07, 0.03]},
        "skill_distance": [[round(float(v), 6) for v in row] for row in skill_distance],
        "markup": [0.0] * ni,
        "industry_growth": [0.01] * ni,
        "io": {"A": [[round(v, 8) for v in row] for row in A_io]},
        "ownership": {"state": [0.40] * ni, "private": [0.55] * ni, "foreign": [0.05] * ni},
    }
    pack = {
        "meta": {
            "name": "ussr_1922",
            "version": "0.1",
            "base_year": 1922,
            "schema_version": 2,
            "description": (
                "1922 年苏联建国时世界环境（粗颗粒历史锚点包 v0.1）：人口约 1.41 亿、"
                "GDP 人均约 974 2011 国际元（Maddison 2020 Former USSR）、就业约 6,000 万；"
                "农业占主导；所有 M2 数据块为 C 级历史占位，非官方校准。"
            ),
            "theory_commitment": "marxian_v1",
        },
        "industries": INDUSTRIES,
        "occupations": OCCUPATIONS,
        "data": data,
        "params": params,
    }
    info = {
        "ipf": ipf_info, "employment_total": float(L.sum()),
        "labor_share": labor_share, "Y0_total_q": float(Y0.sum()),
        "GDP_annual_yi": float(Y0.sum() * 4), "C0_total_q": float(C0.sum()),
        "KC_total": float(KC0.sum()), "lfpr_base": lfpr_base,
    }
    return {"pack": pack, "info": info}


def main() -> None:
    res = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(yaml.safe_dump(res["pack"], sort_keys=False, allow_unicode=True, width=120),
                   encoding="utf-8")
    print("wrote", OUT)
    for k, v in res["info"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
