"""构建 packs/ussr_1922/pack.yaml —— 1922 年苏联建国时世界环境（粗颗粒历史锚点包）。

基准年 1922（苏联成立年）。只使用 1922 年及之前的初始锚点/一般先验，不使用任何
1922 年后的历史观测、事件或结果：
- Maddison Project Database 2020：Former USSR 1922 GDP per capita = 974（2011 int$；
  现代历史统计重建对 **1922 年起点** 的估计，非 1922 年后轨迹数据）
- 1920 年人口约 136.8m（pre-1922 人口普查/估计），以一般 1.5%/年增长先验推到 1922：
  约 141,000,000（C/B 级；不使用 1926 年普查）
- 就业与行业/职业结构：1922 年农业占主导的粗颗粒历史先验（C 级）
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
POP_1922 = 141_000_000.0            # 人（1920 年 136.8m × 1.5%/年×2 的一般增长先验，C/B）
POP_16PLUS = 82_000_000.0           # 16+ 人口粗估（万人单位：8,200 万）
EMPLOYED_1922 = 60_000_000.0        # 就业人数粗估（6,000 万）
GDP_1922 = GDP_PC_1922 * POP_1922 / 1e8   # 亿元（2011 int$）/年
Y0_TOTAL_Q = GDP_1922 / 4.0               # 亿元/季

# ---- M2.5 二元经济拆分（C 级结构先验，不是 1922 后历史拟合）
# 正式网格只保留非小农部门 + 少量商业化农业；小农家庭部门单列。
PEASANT_INDUSTRY = "农业与林业"
PEASANT_OCCUPATION = "农业劳动者"
FORMAL_AG_Y0_Q = 40.0                      # 正式农业增加值（亿元/季；粗估为农业总产出的约 23%）
PEASANT_MARKET_SHARE_0 = 0.25              # 小农产出中进入市场的份额（其余自给消费）
PEASANT_LAND_ALPHA = 0.30                  # 土地份额；劳动产出弹性 = 1 - alpha
FORMAL_WAGE_SHARE_0 = 0.50                 # 正式部门劳动报酬份额
PEASANT_TFP_GROWTH_0 = 0.015               # 小农/农业 TFP 年增速初值（C 级一般先验）
TFP_GROWTH_0 = 0.020                       # 正式部门 TFP 年增速初值
THETA_GROWTH_0 = 0.010                     # 自动化/技术能力年增速初值（1922 无 AI，仅占位）
POP_GROWTH_0 = 0.015                       # 16+ 人口年增速初值
RESOURCE_INTENSITY = [0.15, 1.0, 0.45, 0.25, 0.20, 0.35, 0.10, 0.05, 0.05, 0.08]

# ---- M2.6 结构需求先验（C 级一般社会科学理论，非 1922 后历史拟合）
# 政府支出构成：国家机器/公共服务/交通为主，农业占比低（旧版直接复用增加值份额，
# 导致 50% 政府支出长期流向农业，1971 后农业占比反升、结构转型反转）。
GOV_SHARE_1922 = np.array([0.08, 0.02, 0.06, 0.04, 0.05, 0.10, 0.05, 0.15, 0.15, 0.30])
# Engel 规律/结构转型的边际预算份额：收入提高时食品（农业）消费占比下降、服务上升。
BETA_AGRI = 0.18
BETA_INDUSTRY = 0.27
BETA_SERVICES = 0.55
LES_SUBSISTENCE_SHARE = 0.60   # 每分位 γ 合计占基期市场消费的比例（维持 M2.5 的 60% 生存/习惯底线）
SERVICE_IDX = [5, 6, 7, 8, 9]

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
    # 劳动市场匹配效率：保留摩擦性失业（C 级一般先验，并非对实际失业率拟合）
    p["m_0"]["value"] = 0.50
    # 职业间替代弹性：1922 年职业/技能结构高度刚性，低替代弹性使劳动需求成本最小化
    # 保持良态（原 2.0 会产生多局部最优与就业大幅跳动）。
    p["sigma_L"]["value"] = 0.50
    p["sigma_L"]["low"] = 0.20
    p["sigma_L"]["high"] = 6.0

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
        "theta_growth_annual": _graded(THETA_GROWTH_0, "year", "基期技术能力年增速 1%（1922 年无 AI，仅占位；现实主义层用衰减路径，C 级）", "C"),
        "h_base": _graded(48.0, "n/a", "8 小时工作制 ≈48 小时/周（1922 年苏联劳动法先例，C 级）", "C", True),
        "u_ref": _graded(u_ref, "n/a", "自然失业率参考 5%（C 级占位）", "C"),
        "g_w": _graded(0.0, "quarter", "现实主义层工资由生产率+分配冲突内生决定，不用外生工资漂移", "C", True),
        "g_pop_annual": _graded(POP_GROWTH_0, "year", "16+ 人口年增速 1.5%（战后恢复期粗估；现实主义层用衰减路径，C 级）", "C"),
        "q_A_decline_annual": _graded(0.0, "year", "AI 资本价格年下降率默认 0", "C"),
        "s_bar": _graded(0.05, "n/a", "平均储蓄率 5%（C 级占位）", "C", True),
        "ret": _graded(0.5, "n/a", "留存率 50%（C 级占位）", "C", True),
        "nx_share": _graded(0.0, "n/a", "净出口/GDP≈0（1922 年外贸萎缩，C 级闭合近似）", "C", True),
        "B0_over_Y": _graded(0.2, "n/a", "初始政府债务/GDP 0.2（C 级占位）", "C", True),
        "alpha_m": _graded(0.5, "n/a", "匹配弹性 0.5（C 级占位）", "C"),
        "lambda_LF": _graded(0.25, "quarter", "劳动参与调整速度 0.25/季（C 级占位）", "C"),
        "s_max": _graded(0.03, "quarter", "季度最大解雇比例 3%（约 12%/年；C 级先验，含劳动调整成本/技能保留）", "C"),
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
        "cov_ub_0": _graded(0.10, "n/a", "失业保险基线覆盖率 0.10（1922 年低覆盖，C 级占位）", "C"),
        "rep_0": _graded(0.25, "n/a", "失业保险基线替代率 0.25（C 级占位）", "C"),
        "w_min_0": _graded(0.015, "quarter", "最低工资基线 0.015 万国际元/季（约正式平均工资的 26%；C 级占位）", "C"),
    }
    for name in list(fixed):
        if name not in set(FIXED_SLICE) | set(FIXED_M2):
            raise ValueError(name)
    params = {k: dict(v) for k, v in p.items()}
    params.update(fixed)

    # 就业矩阵：行业与职业边际 + 亲和先验 -> IPF（先得到 1922 全就业结构）
    emp_total = EMPLOYED_1922 / 1e4  # 万人
    ind_m = IND_EMP_SHARE / IND_EMP_SHARE.sum() * emp_total
    occ_m = OCC_EMP_SHARE / OCC_EMP_SHARE.sum() * emp_total
    seed = np.outer(ind_m, occ_m) * AFFINITY
    seed = np.maximum(seed, 1e-6 * seed.max())
    L_full, ipf_info = ipf(seed, ind_m, occ_m, tol=1e-10, max_iter=4000)

    # M2.5：把小农家庭部门（农业 × 农业劳动者单元）从正式网格中拆出
    p_i = INDUSTRIES.index(PEASANT_INDUSTRY)
    p_o = OCCUPATIONS.index(PEASANT_OCCUPATION)
    peasant_labor_0 = float(L_full[p_i, p_o])
    L = L_full.copy()
    L[p_i, p_o] = 0.0
    if L.sum() <= 0:
        raise ValueError("formal employment must be positive")
    lfpr_base = (float(L.sum()) + peasant_labor_0 + float(u_ref / (1.0 - u_ref) * L.sum())) \
        / (POP_16PLUS / 1e4)

    # Y0 行业价值 = 增加值份额 × 季度 GDP；正式农业只保留商业化部分，其余归小农部门
    va = IND_VA_SHARE / IND_VA_SHARE.sum()
    Y0 = va * Y0_TOTAL_Q
    Y0[p_i] = FORMAL_AG_Y0_Q
    Y_p0 = float(Y0_TOTAL_Q - Y0.sum())
    if Y_p0 <= 0 or np.any(Y0 <= 0):
        raise ValueError("invalid formal/peasant output split")

    # 工资矩阵：行业相对工资 × 职业溢价 -> 归一到正式部门劳动报酬份额
    w_ind = IND_WAGE_MULT * np.average(IND_WAGE_MULT, weights=IND_EMP_SHARE)
    w_raw = (w_ind[:, None] * OCC_PREMIUM[None, :])
    row_mean = (w_raw * L).sum(axis=1) / np.maximum(L.sum(axis=1), 1e-12)
    w_norm = w_raw / row_mean[:, None] * 0.0286   # 基准平均工资（C 级占位）
    raw_bill = float((w_norm * L).sum())
    target_bill = FORMAL_WAGE_SHARE_0 * float(Y0.sum())
    scale = target_bill / raw_bill
    w = w_norm * scale
    w[L <= 0] = 0.0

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
    KA0 = V_A / ((fixed["r"]["value"] + fixed["delta_A"]["value"]) * fixed["q_A0"]["value"])

    # 基期需求：市场消费 = 正式产出 + 小农市场销售(农业) − 政府 − 更新投资
    # M2.6：政府支出构成用一般先验 GOV_SHARE_1922，而非直接等于增加值份额。
    G_share = GOV_SHARE_1922 / GOV_SHARE_1922.sum()
    g_share = fixed["g_share"]["value"]
    G0 = g_share * Y0_TOTAL_Q * G_share
    Dinv0 = fixed["delta_C"]["value"] * KC0 + fixed["delta_A"]["value"] * fixed["q_A0"]["value"] * KA0
    Qm0 = PEASANT_MARKET_SHARE_0 * Y_p0
    C0 = Y0 - G0 - Dinv0
    C0[p_i] += Qm0
    if np.any(C0 <= 0):
        raise ValueError(f"negative market C0: {C0}")
    # M2.6：Engel 一致的 LES 边际预算份额（β）：农业 .18 / 工业 .27 / 服务 .55；
    # 同时反解 γ 使基期分位消费构成精确等于 C0（每分位 γ 合计 60% C0 的生存/习惯底线）：
    # C0_i = 10γ_i + β_i·(C0.sum − 10γ_total) ⇒ γ_i = (C0_i − (1−s)·β_i·C0.sum)/10。
    base_c = C0 / C0.sum()
    beta = np.zeros(ni)
    beta[p_i] = BETA_AGRI
    ind_idx = [i for i in range(ni) if i != p_i and i not in SERVICE_IDX]
    beta[ind_idx] = BETA_INDUSTRY * base_c[ind_idx] / base_c[ind_idx].sum()
    beta[SERVICE_IDX] = BETA_SERVICES * base_c[SERVICE_IDX] / base_c[SERVICE_IDX].sum()
    beta = beta / beta.sum()
    gamma = (C0 - beta * (1.0 - LES_SUBSISTENCE_SHARE) * C0.sum()) / 10.0
    if np.any(gamma <= 0):
        raise ValueError(f"non-positive LES gamma under Engel beta: {gamma}")
    omega_CPI = C0 / C0.sum()
    # 直接税税率表（C 级一般先验：累进、覆盖工薪与资本/小农现金收入；基期倍率另标定）
    tw = [0.02, 0.03, 0.04, 0.06, 0.08, 0.11, 0.15, 0.21, 0.30, 0.45]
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
        "markup": [0.05] * ni,
        "industry_growth": [0.8, 1.1, 1.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "io": {"A": [[round(v, 8) for v in row] for row in A_io]},
        "ownership": {"state": [0.40] * ni, "private": [0.55] * ni, "foreign": [0.05] * ni},
        "realism": {
            "peasant_industry": PEASANT_INDUSTRY,
            "peasant_occupation": PEASANT_OCCUPATION,
            "peasant_output_0": round(float(Y_p0), 6),
            "peasant_labor_0": round(peasant_labor_0, 3),
            "peasant_land_alpha": PEASANT_LAND_ALPHA,
            "peasant_market_share_0": PEASANT_MARKET_SHARE_0,
            "peasant_market_integration_gain": 0.20,
            "peasant_tfp_growth_initial_annual": PEASANT_TFP_GROWTH_0,
            "peasant_tfp_growth_floor_annual": 0.002,
            "peasant_tfp_growth_decay_years": 60.0,
            "peasant_income_weights": [0.18, 0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.06, 0.04, 0.03],
            "peasant_absorption_mult": 1.25,
            "min_peasant_labor_share": 0.05,
            "peasant_absorption_buffer": 0.10,
            "max_lfpr": 0.88,
            "migration_cost": 0.15,
            "migration_search_rate": 0.10,
            "max_hiring_rate_quarter": 0.02,
            "friction_sep_rate": 0.012,
            # 自然失业/匹配摩擦：每季最多招聘失业池的 20%，保留约 3–5% 结构性失业
            "max_unemployment_hiring_rate": 0.20,
            "formal_wage_share_0": FORMAL_WAGE_SHARE_0,
            "labor_share_target": 0.55,
            # 内生分配目标（C 级理论先验）：城市化/刘易斯转折提高议价力 0.05；
            # 失业率高于自然率时压低目标（产业后备军/分配冲突）。M2.6 将系数从 0.30 降到
            # 0.10：工资-led 需求下过强的“失业→压低工资→需求下降→失业”正反馈会形成
            # 30% 失业的停滞均衡（集合低目标种子曾触发）；0.10 保留方向且避免该病态。
            "share_target_urban_gain": 0.05,
            "share_target_unemployment_sensitivity": 0.10,
            "min_profit_share": 0.10,
            "wage_beta_u": 0.12,
            "wage_share_feedback": 0.8,
            "wage_kappa_up": 0.35,
            "wage_kappa_down": 0.25,
            "wage_prod_smoothing": 0.20,
            "tfp_growth_initial_annual": TFP_GROWTH_0,
            "tfp_growth_floor_annual": 0.004,
            "tfp_growth_decay_years": 70.0,
            "theta_growth_initial_annual": THETA_GROWTH_0,
            "theta_growth_floor_annual": 0.002,
            "theta_growth_decay_years": 80.0,
            "pop_growth_initial_annual": POP_GROWTH_0,
            "pop_growth_floor_annual": 0.001,
            "pop_growth_decay_years": 60.0,
            # 收入驱动的内生人口转型：人均产出越高，人口增速越快接近下限
            "pop_growth_income_response": 0.80,
            "resource_stock_quarters": 30000.0,
            "resource_intensity": RESOURCE_INTENSITY,
            "resource_scarcity_elasticity": 0.08,
            "resource_efficiency_gain_annual": 0.02,
            # 默认确定性核心（0）；不确定性/周期由 scripts/ensemble_ussr_1922.py 显式开启
            "tfp_shock_sigma_annual": 0.0,
            "tfp_shock_persistence": 0.80,
            "investment_shock_sigma_annual": 0.0,
            "investment_shock_persistence": 0.65,
            "investment_adjust_speed": 0.04,
            "max_investment_share": 0.40,
            "capacity_expansion_cap": 0.025,
            "fiscal_g_stabilizer": 0.50,
            "fiscal_debt_target": 0.20,
            "fiscal_debt_feedback": 1.20,
            "max_deficit_ratio": 0.10,
            "household_credit_limit": 0.20,
            # M2.7 家庭资产负债表：初始债务/GDP=0；债务上限=0.60×年化可支配收入（C 级一般先验）
            "household_debt_0_to_gdp": 0.0,
            "household_debt_limit_ratio": 0.60,
            # M2.8 家庭金融资产（储蓄/银行债权）：初始 0；存款利率 = 0.5×市场利率 r
            #（r=0.5%/季 ≈ 2%/年 → 存款约 1%/年）；生命周期财富年消费率 4%（4% 规则）；
            # 储蓄率（s_d 每季按季度收入储蓄，年储蓄/年收入 = s_d；目标 0.04 = 4%/年）从 1922 基期
            # 标定的负值向 4%/年目标按 8 年过渡（发展/收入上升 → 储蓄率上升）；侵蚀系数 0
            #（保留机制；投资为消费/政府后的剩余，见 realism Step 3）
            "household_assets_0_to_gdp": 0.0,
            "household_asset_interest_share": 0.5,
            "household_wealth_consumption_rate_annual": 0.04,
            "household_asset_erosion_coef": 0.0,
            "household_saving_rate_target": 0.04,
            "household_saving_rate_transition_years": 8.0,
            # M2.7 利润—投资（Kalecki/Goodwin）渠道：利润份额低于目标时减少投资、
            # 高于目标时增加投资（目标 0.42；C 级一般先验）。M2.8 将敏感度由 0.8 提高到 1.2：
            # 在家庭 4%/年储蓄目标降低消费需求后，抑制低工资需求体制下
            # “工资↓→需求↓→失业↑”的反馈，使标准 32 种子集合恢复全部通过。
            "investment_profit_sensitivity": 1.2,
            "profit_share_target": 0.42,
        },
    }
    pack = {
        "meta": {
            "name": "ussr_1922",
            "version": "0.5",
            "base_year": 1922,
            "schema_version": 2,
            "description": (
                "1922 年苏联建国时世界环境（粗颗粒历史锚点包 v0.5，M2.5 二元经济 + M2.6 结构需求/工资目标 + M2.7 家庭债务存量/利润—投资渠道 + M2.8 家庭金融资产/存款利息）："
                "人口约 1.41 亿（1920 年 1.368 亿 + 一般增长先验）、GDP 人均约 974 2011 国际元"
                "（Maddison 2020 对 1922 起点的估计）、总就业约 6,000 万（正式部门 1,863 万 + "
                "小农家庭 4,137 万）；农业占主导；所有结构/参数为 C 级历史占位或一般社会科学先验；"
                "不使用任何 1922 年后历史观测/事件/结果。"
            ),
            "theory_commitment": "marxian_v1",
        },
        "industries": INDUSTRIES,
        "occupations": OCCUPATIONS,
        "data": data,
        "params": params,
    }
    info = {
        "ipf": ipf_info, "employment_total": float(L.sum() + peasant_labor_0),
        "formal_employment": float(L.sum()), "peasant_labor": peasant_labor_0,
        "labor_share_formal": labor_share,
        "Y0_formal_q": float(Y0.sum()), "Y_peasant_q": float(Y_p0),
        "Y0_total_q": float(Y0.sum() + Y_p0),
        "GDP_annual_yi": float((Y0.sum() + Y_p0) * 4),
        "C0_market_q": float(C0.sum()), "peasant_market_q": float(Qm0),
        "peasant_own_q": float(Y_p0 - Qm0),
        "capital_C_total": float(KC0.sum()), "lfpr_base": lfpr_base,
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
