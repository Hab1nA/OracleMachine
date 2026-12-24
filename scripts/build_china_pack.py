"""构建 packs/china_coarse/pack.yaml —— socsim 中国粗颗粒参数包 v0.2（含 M2 data 块）。

用法（仓库根目录）：
    uv run python scripts/build_china_pack.py

所有锚点数字、来源与置信等级集中在下方常量里；本脚本做：
  1) 七普长表 20 门类 / 12 职业组样本 → 10 行业组 × 12 职业组的就业矩阵（IPF 合成）；
  2) 行业工资（2024 城镇非私营）× 职业溢价 → 10×12 工资矩阵，并整体缩放到
     ΣwL = 52% × GDP（劳动报酬份额锚）；
  3) AI 暴露度：Frey–Osborne 自动化概率与 Eloundou LLM 暴露代理的等权平均 × 行业调制；
  4) Y0 = 分行业增加值份额 × GDP/4；K^C 由 Y0 − V_Z 残差反解（使劳动份额 = 52%）；
  5) NX_share 行业分摊、G_share（切片占位约定：按增加值份额）、g_share=政府消费/GDP；
  6) 19 个 free 参数 + 33 个 fixed 参数（9 个切片/基础 + 24 个 M2 标量；M2 标量为 C 级占位）
     + M2 data 块（消费/投资/税/分位/人口/技能距离/加成/行业增速，C 级占位）。

诚实的说明：这是粗颗粒近似锚点（A/B/C 级混合），不是官方校准的 CGE。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from socsim.datafeas import ipf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "packs" / "china_coarse" / "pack.yaml"

# ============================================================ 维度（spec §6.2）

INDUSTRIES = [
    "农林牧渔业",
    "制造业（含采矿、电力热力燃气水）",
    "建筑业",
    "批发和零售业",
    "住宿和餐饮业",
    "交通运输、仓储和邮政业",
    "信息传输、软件和信息技术服务业",
    "金融、房地产、租赁和商务服务业",
    "教育、卫生、科研与技术服务",
    "文化体育娱乐、居民服务、公共管理与社会组织",
]
OCCUPATIONS = [
    "单位负责人",
    "专业技术人员-科研与工程",
    "专业技术人员-信息技术",
    "专业技术人员-教育",
    "专业技术人员-医疗健康",
    "专业技术人员-金融/法律/文化传媒及其他专业",
    "办事人员及有关人员",
    "商业与销售服务人员",
    "生活服务与安保人员",
    "农林牧渔生产人员",
    "生产制造、建筑与运输设备操作人员",
    "其他",
]

# ============================================================ 锚点（来源见 SOURCES.md）

# 2020 七普长表表 4-4《各地区分性别、行业大类的就业人口》—— 20 门类样本（万人）
# 来源：https://www.stats.gov.cn/sj/pcsj/rkpc/7rp/zk/html/B0404.jpg （长表 10% 抽样，未加权；仅用占比）
CENSUS2020_IND_SAMPLE = {
    "A": 1349.6, "B": 56.9, "C": 1185.3, "D": 57.3, "E": 740.0,
    "F": 926.2, "G": 327.7, "H": 321.7, "I": 113.0, "J": 96.3,
    "K": 125.1, "L": 180.0, "M": 84.5, "N": 51.8, "O": 228.9,
    "P": 271.6, "Q": 134.1, "R": 47.2, "S": 265.8, "T": 0.1,
}
# 20 门类 → 10 行业组（0-based）
IND_GROUP = {
    "A": 0, "B": 1, "C": 1, "D": 1, "E": 2, "F": 3, "G": 5, "H": 4, "I": 6,
    "J": 7, "K": 7, "L": 7, "M": 8, "P": 8, "Q": 8,
    "N": 9, "O": 9, "R": 9, "S": 9, "T": 9,
}

# 2020 七普长表表 4-6 —— 按 12 职业组的样本（万人）；来源：
# https://www.stats.gov.cn/sj/pcsj/rkpc/7rp/zk/html/B0406.jpg
CENSUS2020_OCC_SAMPLE = np.array([
    144.8, 214.4, 54.9, 221.7, 114.0, 187.9,
    374.3, 925.4, 596.3, 1347.1, 1692.6, 689.8,
])

# 2024 城镇非私营单位分行业就业人员年平均工资（元/年）
# 来源：《中国统计年鉴 2025》表 4-12 https://www.stats.gov.cn/sj/ndsj/2025/html/C04-12.jpg
WAGE_2024 = {
    "A": 67475, "B": 140706, "C": 107987, "D": 150285, "E": 89519,
    "F": 129658, "G": 127889, "H": 60240, "I": 238966, "J": 201883,
    "K": 91912, "L": 110353, "M": 175425, "N": 68315, "O": 68159,
    "P": 126185, "Q": 143173, "R": 126040, "S": 114840,
}

# 2023 分行业增加值（亿元，现价）
# 来源：《中国统计年鉴 2025》表 3-6 https://www.stats.gov.cn/sj/ndsj/2025/html/C03-06.jpg
VA_2023 = {
    "A": 93967.0, "B": 35613.9, "C": 323754.6, "D": 32814.5, "E": 86640.6,
    "F": 130809.7, "G": 56438.3, "H": 23084.2, "I": 57498.4, "J": 93926.9,
    "K": 87981.5, "L": 50438.9, "M": 34088.4, "N": 7997.9, "O": 23418.2,
    "P": 49398.6, "Q": 31970.2, "R": 10692.8, "S": 63737.2,
}

# 宏观锚点（2024，亿元/年 或 万人）
TOTAL_EMPLOYED_2024 = 73439.0      # 全国就业人员（万人），《中国统计年鉴 2025》表 4-2
GDP_2024 = 1349083.5               # 生产法 GDP（亿元/年），表 3-1
EXPEND_GDP_2024 = 1349210.0        # 支出法 GDP（亿元/年），表 3-10
GOV_CONS_2024 = 224397.0           # 政府消费支出（亿元/年），表 3-10/3-11
NET_EXPORTS_2024 = 38289.0         # 货物和服务净出口（亿元/年），表 3-10/3-11
LABOR_SHARE_ANCHOR = 0.52          # 劳动者报酬/GDP 锚（资金流量表 2018–2023: 51.3–53.1%，2020=52.2%）

# 职业溢价（相对工资，按 12 职业组；C 级先验：基于职业层级与任务复杂度的粗估）
OCC_PREMIUM = np.array([2.20, 1.55, 1.90, 1.15, 1.30, 1.55, 0.95, 0.85, 0.72, 0.60, 0.85, 0.80])

# 行业-职业结构先验（10×12，C 级：仅用于 IPF 的种子结构）
AFFINITY = np.array([
    [0.5, 0.4, 0.1, 0.2, 0.1, 0.2, 0.4, 0.3, 0.3, 20.0, 1.2, 0.3],   # 农林牧渔
    [1.0, 2.0, 1.5, 0.2, 0.2, 0.5, 1.2, 0.6, 0.6, 0.5, 6.0, 1.0],    # 制造+采矿+电力
    [1.0, 1.5, 0.3, 0.2, 0.2, 0.3, 1.0, 0.4, 0.6, 0.5, 10.0, 0.8],   # 建筑
    [1.5, 0.6, 0.5, 0.2, 0.2, 0.5, 1.5, 8.0, 1.2, 0.2, 1.0, 0.8],    # 批发零售
    [0.6, 0.3, 0.2, 0.2, 0.3, 0.3, 0.8, 2.0, 8.0, 0.2, 0.8, 0.6],    # 住宿餐饮
    [0.8, 0.5, 0.4, 0.1, 0.1, 0.3, 1.5, 0.6, 0.8, 0.2, 4.0, 3.0],    # 交运仓储邮政
    [1.0, 2.0, 10.0, 0.2, 0.1, 0.6, 1.5, 0.5, 0.3, 0.1, 0.3, 0.8],   # 信息传输软件IT
    [2.0, 2.0, 1.0, 0.2, 0.2, 4.0, 2.5, 1.5, 1.0, 0.1, 0.6, 1.5],    # 金融房地产租赁商务
    [1.2, 1.8, 0.5, 8.0, 8.0, 0.8, 1.2, 0.4, 0.5, 0.2, 0.4, 0.8],    # 教育卫生科研
    [1.5, 1.2, 0.5, 0.8, 0.8, 1.0, 2.0, 1.2, 3.0, 0.5, 1.0, 2.0],    # 文体娱居民服务公共管理
])

# AI 暴露度（C 级先验）：
#   Frey–Osborne (2017) 按 12 组汇总的自动化概率均值
FREY = np.array([0.158, 0.263, 0.221, 0.225, 0.260, 0.341, 0.838, 0.648, 0.552, 0.794, 0.749, 0.40])
#   Eloundou et al. (2023) Job Zone 暴露代理（β 中值，按组映射）
LLM_PROXY = np.array([0.44, 0.49, 0.50, 0.48, 0.48, 0.48, 0.29, 0.22, 0.18, 0.12, 0.18, 0.20])
#   行业调制因子（任务数字化程度：信息/金地商高，建筑/农林低）
IND_FACTOR = np.array([0.85, 0.90, 0.75, 0.95, 0.85, 0.85, 1.10, 1.10, 1.00, 0.95])

# 净出口行业分摊（除制造业外，先验值：份额 of 本行业 Y0；制造业由总量残差反解）
NX_OTHER = np.array([-0.01, 0.0, 0.0, -0.02, 0.0, -0.03, 0.01, -0.01, 0.0, 0.0])

# 参数（free 19：与 mini_slice 同源的文献/先验；fixed 33：9 个基础锚点 + 24 个 M2 标量占位）
FREE_PARAMS = {
    "sigma": dict(value=1.0, low=0.3, high=3.0, dist="uniform", frequency="n/a",
                  source="文献区间（C 级）；Chirinko(2008) 0.4–0.6；Havránek et al.(2019) 均值≈0.9（校正后≈0.3）",
                  source_grade="C", note="E–N 束间替代弹性；不预设 >1"),
    "rho": dict(value=2.0, low=0.3, high=3.0, dist="uniform", frequency="n/a",
                source="切片默认取 2（替代情形）；先验 [0.3,3]（C 级）", source_grade="C",
                note="暴露任务内劳动↔AI 替代弹性；不预设 >1"),
    "sigma_L": dict(value=2.0, low=1.05, high=6.0, dist="uniform", frequency="n/a",
                    source="束内跨职业 CES 弹性先验（C 级）", source_grade="C"),
    "kappa": dict(value=1.0, low=0.3, high=1.0, dist="uniform", frequency="n/a",
                  source="K^C–Z 替代弹性，域 (0,1]（C 级）", source_grade="C"),
    "nu": dict(value=0.0, low=0.0, high=0.03, dist="uniform", frequency="quarter",
               source="新任务扩张（C 级；M1 切片未启用）", source_grade="C"),
    "kappa_comp": dict(value=0.5, low=0.0, high=2.0, dist="uniform", frequency="n/a",
                       source="互补系数 κ_comp 先验（C 级）", source_grade="C"),
    "lambda_A": dict(value=0.03, low=0.0, high=0.2, dist="uniform", frequency="quarter",
                     source="AI 投资调整速度（C 级；切片未启用）", source_grade="C"),
    "lambda_C": dict(value=0.015, low=0.0, high=0.1, dist="uniform", frequency="quarter",
                     source="常规投资调整速度（C 级；切片未启用）", source_grade="C"),
    "kappa_p": dict(value=0.2, low=0.0, high=1.0, dist="uniform", frequency="quarter",
                    source="价格粘性（C 级；切片未启用）", source_grade="C"),
    "kappa_u": dict(value=0.05, low=0.0, high=0.5, dist="uniform", frequency="quarter",
                    source="超额需求价格压力（C 级；切片未启用）", source_grade="C"),
    "chi": dict(value=0.5, low=0.0, high=1.0, dist="uniform", frequency="n/a",
                source="议价权重（C 级；切片未启用）", source_grade="C"),
    "beta_u": dict(value=0.3, low=0.0, high=3.0, dist="uniform", frequency="n/a",
                   source="工资曲线斜率（C 级；切片未启用）", source_grade="C"),
    "kappa_w_ratio": dict(value=0.4, low=0.05, high=1.0, dist="uniform", frequency="n/a",
                          source="κ_dn/κ_up（C 级；切片未启用）", source_grade="C"),
    "eps_w": dict(value=0.1, low=0.0, high=1.0, dist="uniform", frequency="n/a",
                  source="参与工资弹性（C 级；切片未启用）", source_grade="C"),
    "eps_u": dict(value=-0.05, low=-1.0, high=0.0, dist="uniform", frequency="n/a",
                  source="参与失业弹性（C 级；切片未启用）", source_grade="C"),
    "eps_ubi": dict(value=-0.02, low=-0.5, high=0.0, dist="uniform", frequency="n/a",
                    source="参与 UBI 弹性（C 级；切片未启用）", source_grade="C"),
    "theta_m": dict(value=0.5, low=0.1, high=5.0, dist="uniform", frequency="n/a",
                    source="技能距离衰减（C 级；切片未启用）", source_grade="C"),
    "m_0": dict(value=0.5, low=0.05, high=2.0, dist="uniform", frequency="n/a",
                source="匹配尺度（C 级；切片未启用）", source_grade="C"),
    "b_ub": dict(value=0.1, low=0.0, high=0.5, dist="uniform", frequency="n/a",
                 source="保留工资对 UB 增量系数（C 级；切片未启用）", source_grade="C"),
}

FIXED_PARAMS = {
    "delta_C": dict(value=0.0147, frequency="quarter",
                    source="折旧率≈6%/年（资本存量折旧常用设定，C 级）；季度化 (1.06)^(1/4)−1≈0.0147",
                    source_grade="C"),
    "delta_A": dict(value=0.0378, frequency="quarter",
                    source="AI 资本折旧率≈16%/年（C 级）；季度化 (1.16)^(1/4)−1≈0.0378",
                    source_grade="C"),
    "r": dict(value=0.005, frequency="quarter",
              source="实际利率≈2%/年（中国 10 年期国债收益率约 1.7% 附近的近似，C 级）；季度化 0.005",
              source_grade="C"),
    "theta0": dict(value=1.0, frequency="n/a", source="基期 AI 能力指数（归一）", source_grade="C"),
    "q_A0": dict(value=1.0, frequency="n/a", source="基期 AI 资本价格（归一）", source_grade="C"),
    "ai_share_0": dict(value=0.03, frequency="n/a",
                       source="基期 AI/自动化资本服务成本占暴露任务成本份额先验≈3%（C 级；无官方口径，可情景调整）",
                       source_grade="C"),
    "g_share": dict(value=round(GOV_CONS_2024 / EXPEND_GDP_2024, 4), frequency="n/a",
                    source="2024 年政府消费支出/GDP = 224,397/1,349,210 = 16.63%（《中国统计年鉴 2025》表 3-10/3-11，A/B 级）",
                    source_grade="B"),
    "theta_growth_annual": dict(value=0.05, frequency="year",
                                source="切片默认技术路径示例：θ 年增 5%（C 级情景先验，非预测；M2 后由 tech.ai_progress 卡覆盖）",
                                source_grade="C"),
    "h_base": dict(value=44.0, frequency="n/a",
                   source="每周工时 44 小时（C 级先验/测量选择，非官方统计；用于劳动时间账口径）",
                   source_grade="C", value_choice=True),
    # M2 固定标量（先验/占位，M4 标定；均 C 级）
    "u_ref": dict(value=0.053, frequency="n/a", source="自然失业率参考值 5.3%（C 级先验；不由调查失业率校准）", source_grade="C"),
    "g_w": dict(value=0.0037, frequency="quarter", source="工资常模季度增速 0.37%/季（≈1.5%/年，C 级占位；M4 校准）",
                source_grade="C", value_choice=True),
    "g_pop_annual": dict(value=-0.002, frequency="year", source="16+ 人口年增速 -0.2%（C 级占位；老龄化/负增长，M4 再校准）", source_grade="C"),
    "q_A_decline_annual": dict(value=0.0, frequency="year", source="AI 资本价格年下降率默认 0（C 级占位；由 tech.ai_progress 卡覆盖）", source_grade="C"),
    "s_bar": dict(value=0.05, frequency="n/a", source="平均储蓄率 5%（C 级占位；M4 标定）", source_grade="C", value_choice=True),
    "ret": dict(value=0.5, frequency="n/a", source="留存率 50%（C 级先验；M4 标定）", source_grade="C", value_choice=True),
    "nx_share": dict(value=0.0283788, frequency="n/a", source="净出口/支出法 GDP ≈2.84%（由 2024 净出口 38,289 亿元锚；C 级占位）", source_grade="C", value_choice=True),
    "B0_over_Y": dict(value=0.6, frequency="n/a", source="初始政府债务/GDP = 0.6（C 级占位；价值选择）", source_grade="C", value_choice=True),
    "alpha_m": dict(value=0.5, frequency="n/a", source="匹配函数弹性 α_m=0.5（C 级先验）", source_grade="C"),
    "lambda_LF": dict(value=0.25, frequency="quarter", source="劳动参与调整速度 λ_LF=0.25/季（C 级先验）", source_grade="C"),
    "s_max": dict(value=0.08, frequency="quarter", source="每季最多解雇比例 8%（C 级先验）", source_grade="C"),
    "kappa_s_E": dict(value=0.15, frequency="n/a", source="在职搜索进入候选池份额 0.15（C 级先验）", source_grade="C"),
    "kappa_s_I": dict(value=0.05, frequency="n/a", source="非活动进入候选池份额 0.05（C 级先验）", source_grade="C"),
    "kappa_up": dict(value=0.5, frequency="quarter", source="工资上调调整速度 0.5（C 级先验；κ_dn=κ_up×κ_w_ratio）", source_grade="C"),
    "b_ubi": dict(value=0.05, frequency="n/a", source="UBI 对保留工资的增量系数 0.05（C 级先验）", source_grade="C"),
    "g_nonrigid_share": dict(value=0.4, frequency="n/a", source="财政 cut 模式下可压缩政府购买份额 0.4（C 级先验）", source_grade="C"),
    "pension_cuttable_share": dict(value=0.5, frequency="n/a", source="可压缩养老金份额 0.5（C 级先验）", source_grade="C"),
    "cost_per_participant_quarter": dict(value=0.5, frequency="quarter", source="再培训人均成本 0.5 万元/季（C 级占位）", source_grade="C"),
    "theta_adult": dict(value=0.95, frequency="n/a", source="18+ 占 16+ 人口比例 0.95（C 级先验）", source_grade="C"),
    "pen_t": dict(value=0.54, frequency="quarter", source="人均养老金 0.54 万元/季（按养老金支出≈5% GDP 粗估，C 级）", source_grade="C", value_choice=True),
    "elig_share": dict(value=0.25, frequency="n/a", source="养老金领取资格人口份额 0.25（C 级占位）", source_grade="C"),
    "cov_ub_0": dict(value=0.4, frequency="n/a", source="失业保险基线覆盖率 0.4（C 级占位）", source_grade="C"),
    "rep_0": dict(value=0.4, frequency="n/a", source="失业保险基线替代率 0.4（C 级占位）", source_grade="C"),
    "w_min_0": dict(value=0.0, frequency="quarter", source="最低工资基线 0（C 级占位）", source_grade="C"),
}


def _group_sum(by_code: dict[str, float], weights: dict[str, float] | None = None) -> np.ndarray:
    n = len(INDUSTRIES)
    num = np.zeros(n)
    den = np.zeros(n)
    for code, val in by_code.items():
        g = IND_GROUP[code]
        if weights is None:
            num[g] += val
        else:
            w = weights.get(code, 0.0)
            if w <= 0:
                continue
            num[g] += val * w
            den[g] += w
    return num if weights is None else num / den


def build() -> dict:
    ni, no = len(INDUSTRIES), len(OCCUPATIONS)

    # ---- 1) 就业矩阵：七普长表占比 × 2024 总就业 → IPF
    ind_margin_share = _group_sum(CENSUS2020_IND_SAMPLE)
    ind_margin_share = ind_margin_share / ind_margin_share.sum()
    occ_share = CENSUS2020_OCC_SAMPLE / CENSUS2020_OCC_SAMPLE.sum()
    ind_margin = ind_margin_share * TOTAL_EMPLOYED_2024   # 万人
    occ_margin = occ_share * TOTAL_EMPLOYED_2024          # 万人
    seed = np.outer(ind_margin_share, occ_share) * AFFINITY
    L, ipf_info = ipf(seed, ind_margin, occ_margin, tol=1e-10, max_iter=2000)
    assert L.shape == (ni, no)

    # ---- 2) 工资：2024 非私营分行业工资（按七普就业加权到 10 组）× 职业溢价
    w_ind_annual = _group_sum(WAGE_2024, weights=CENSUS2020_IND_SAMPLE)   # 元/年
    w_ind_q = w_ind_annual / 1e4 / 4.0                                     # 万元/季
    prem = OCC_PREMIUM
    w_raw_q = w_ind_q[:, None] * prem[None, :]                             # 万元/季
    row_mean = (w_raw_q * L).sum(axis=1) / L.sum(axis=1)
    w_norm = w_raw_q / row_mean[:, None] * w_ind_q[:, None]                # 行业内就业加权均值 = 行业工资
    raw_bill = float((w_norm * L).sum())                                  # 亿元/季
    target_bill = LABOR_SHARE_ANCHOR * GDP_2024 / 4.0                     # 亿元/季
    scale = target_bill / raw_bill
    w = w_norm * scale                                                    # 万元/季

    # ---- 3) AI 暴露度
    occ_exp = (FREY + LLM_PROXY) / 2.0
    x = np.clip(occ_exp[None, :] * IND_FACTOR[:, None], 0.02, 0.98)

    # ---- 4) Y0 = 增加值份额 × GDP/4；K^C 由劳动份额锚反解
    va = _group_sum(VA_2023)
    va_share = va / va.sum()
    Y0 = va_share * (GDP_2024 / 4.0)                                      # 亿元/季
    r_C = FIXED_PARAMS["r"]["value"] + FIXED_PARAMS["delta_C"]["value"]
    ai0 = FIXED_PARAMS["ai_share_0"]["value"]
    W_i = (w * L).sum(axis=1)                                             # 亿元/季（万人×万元/季）
    V_E = (w * x * L).sum(axis=1)
    V_A = ai0 / (1.0 - ai0) * V_E
    V_Z = W_i + V_A
    KC0 = (Y0 - V_Z) / r_C                                                # 亿元
    assert np.all(KC0 > 0), f"negative capital share in industries: {np.where(KC0 <= 0)[0]}"
    labor_share_check = float(W_i.sum() / Y0.sum())

    # ---- 5) 需求块
    nx_share = NX_OTHER.copy()
    target_nx_annual = NET_EXPORTS_2024                                   # 亿元/年
    other_nx_annual = 4.0 * float((nx_share * Y0).sum())
    nx_share[1] = (target_nx_annual - other_nx_annual) / (4.0 * Y0[1])
    g_share_vec = va_share.copy()                                         # 切片占位：按增加值份额
    nx_total_check = float(4.0 * (nx_share * Y0).sum() / EXPEND_GDP_2024)

    # ---- 5b) M2 中观内核默认数据（C 级占位；详见 SOURCES.md）
    import math
    ni = len(INDUSTRIES)
    r_A0 = (FIXED_PARAMS["r"]["value"] + FIXED_PARAMS["delta_A"]["value"]) * FIXED_PARAMS["q_A0"]["value"]
    KA0 = V_A / r_A0
    # 基期消费必须扣除基期更新投资（对角 B^I 下 D_inv0_i = δ_C K^C_i + δ_A q_A0 K^A_i）
    D_inv0 = FIXED_PARAMS["delta_C"]["value"] * KC0 + FIXED_PARAMS["delta_A"]["value"] * FIXED_PARAMS["q_A0"]["value"] * KA0
    G_vec = g_share_vec * (FIXED_PARAMS["g_share"]["value"] * Y0.sum())
    C0 = Y0 - nx_share * Y0 - G_vec - D_inv0
    assert np.all(C0 > 0), f"non-positive baseline C0: {C0}"
    beta = C0 / C0.sum()
    gamma = 0.03 * C0  # LES 每分位最低消费；10 个分位合计 0.3*C0（基期复现：10γ+β(B−10Σγ)=C0）
    B_I = [[1.0 if i == j else 0.0 for j in range(ni)] for i in range(ni)]
    omega_CPI = C0 / C0.sum()
    tw = [0.35 * ((d - 0.5) / 10.0) ** 2 for d in range(1, 11)]
    dec = {
        "sigma_W": [0.0191, 0.0321, 0.0429, 0.0539, 0.0663, 0.0809, 0.0995, 0.1253, 0.1680, 0.3120],
        "sigma_adult": [0.1] * 10,
        "sigma_pen": [0.04, 0.05, 0.07, 0.08, 0.10, 0.11, 0.13, 0.14, 0.14, 0.14],
        "sigma_ub": [0.15, 0.14, 0.13, 0.12, 0.11, 0.10, 0.08, 0.07, 0.06, 0.04],
        "omega_K": [0.0, 0.0, 0.01, 0.01, 0.02, 0.03, 0.05, 0.08, 0.15, 0.65],
        "omega_B": [0.0, 0.0, 0.0, 0.01, 0.01, 0.02, 0.04, 0.07, 0.20, 0.65],
        "g_s": [0.5, 0.6111, 0.7222, 0.8333, 0.9444, 1.0556, 1.1667, 1.2778, 1.3889, 1.5],
    }
    no = len(OCCUPATIONS)
    prem = OCC_PREMIUM
    def _d(a: int, b: int) -> float:
        if a == b:
            return 0.0
        base = 0.8 * abs(math.log(float(prem[a] / prem[b]))) / math.log(2.2 / 0.6)
        return float(min(1.0, base + 0.2))
    skill_distance = [[_d(a, b) for b in range(no)] for a in range(no)]
    pop_0 = 117000.0   # 16+ 人口粗估（万人）
    lfpr_base = float(L.sum()) / ((1.0 - FIXED_PARAMS["u_ref"]["value"]) * pop_0)
    m2_data = {
        "consumption": {"beta": [round(float(v), 8) for v in beta],
                        "gamma": [round(float(v), 6) for v in gamma]},
        "investment": {"B_I": B_I},
        "tax": {"t_w": [round(float(v), 8) for v in tw],
                "omega_CPI": [round(float(v), 8) for v in omega_CPI],
                "tau_c": [0.0] * ni},
        "deciles": dec,
        "demography": {"pop_0": pop_0, "pop_growth_annual": FIXED_PARAMS["g_pop_annual"]["value"],
                       "lfpr_base": round(lfpr_base, 8),
                       "nlf_band": [0.12, 0.06, 0.07, 0.10, 0.20, 0.45],
                       "sigma_I_age": [0.25, 0.25, 0.20, 0.15, 0.10, 0.05]},
        "skill_distance": [[round(v, 6) for v in row] for row in skill_distance],
        "markup": [0.0] * ni,
        "industry_growth": [FIXED_PARAMS["g_w"]["value"]] * ni,
        "io": {"A": [[round(0.2 * float(va_share[i]), 8) for _ in range(ni)] for i in range(ni)]},
        "ownership": {"state": [0.25] * ni, "private": [0.65] * ni, "foreign": [0.10] * ni},
    }

    # ---- 6) 组装
    params = {}
    for name, d in FREE_PARAMS.items():
        params[name] = {"class": "free", **d}
    fixed = {k: dict(v) for k, v in FIXED_PARAMS.items()}
    fixed["nx_share"]["value"] = round(nx_total_check, 8)
    fixed["nx_share"]["low"] = fixed["nx_share"]["high"] = fixed["nx_share"]["value"]
    for name, d in fixed.items():
        params[name] = {"class": "fixed", "low": d["value"], "high": d["value"], "dist": "fixed", **d}

    pack = {
        "meta": {
            "name": "china_coarse",
            "version": "0.2",
            "base_year": 2024,
            "schema_version": 2,
            "description": (
                "中国粗颗粒参数包 v0.2（10 行业 × 12 职业组，含 M2 中观默认数据块）："
                "结构锚=2020 七普长表样本占比，总量按 2024 年就业 73,439 万与 GDP 1,349,084 亿元缩放；"
                "工资锚=2024 城镇非私营结构（整体缩放使劳动报酬份额=52%）；M2 数据块为 C 级占位；"
                "详见 packs/china_coarse/SOURCES.md"
            ),
            "theory_commitment": "marxian_v1",
        },
        "industries": INDUSTRIES,
        "occupations": OCCUPATIONS,
        "data": {
            "employment": np.round(L, 3).tolist(),
            "wages": np.round(w, 5).tolist(),
            "exposure": np.round(x, 4).tolist(),
            "capital_C": np.round(KC0, 2).tolist(),
            "demand": {
                "NX_share": [round(float(v), 5) for v in nx_share],
                "G_share": [round(float(v), 8) for v in g_share_vec],
            },
            **m2_data,
        },
        "params": params,
    }

    info = {
        "ipf": ipf_info,
        "total_employment": float(L.sum()),
        "labor_share": labor_share_check,
        "scale": scale,
        "nx_gdp_share": nx_total_check,
        "Y0_total_q": float(Y0.sum()),
        "KC_total": float(KC0.sum()),
        "C0_total_q": float(C0.sum()),
        "C0_min": float(C0.min()),
        "psi_by_ind": [round(float(v), 4) for v in (r_C * KC0 / Y0)],
    }
    return {"pack": pack, "info": info}


def main() -> None:
    res = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        yaml.safe_dump(res["pack"], sort_keys=False, allow_unicode=True, width=120),
        encoding="utf-8",
    )
    print(f"wrote {OUT}")
    for k, v in res["info"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
