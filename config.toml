"""
spc_core.py
============
공정능력분석(Process Capability) + 통계적공정관리(SPC) 분석 엔진.

홍익대 스마트제조 강의록(08 공정능력분석 / 09 통계적공정관리)의 수식을
그대로 구현했습니다. 모든 불편화 상수/수식은 강의록 기준을 따릅니다.

- 단기 공정능력지수 Cp, Cpk  : 군내변동(within)만 고려, sigma_within = s_p / c4(d)
- 장기 공정능력지수 Pp, Ppk  : 군내+군간(overall) 고려, sigma_overall = s / c4(n)
- 계량형 관리도  Xbar-R, Xbar-S, I-MR
- 계수형 관리도  P, NP, C, U
- Nelson's Rules 8종 이상탐지
- 관리도 재작성(이상 부분군 반복 제거)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gamma
from scipy.stats import shapiro, boxcox, norm, probplot


# ──────────────────────────────────────────────────────────────────────────
# 1. 불편화 상수 (Unbiased Constants)
#    강의록 표(N=1..25)를 내장. 표에 없으면 근사식/감마함수로 계산.
# ──────────────────────────────────────────────────────────────────────────

# 공정능력분석용 상수표 (스마트제조 08, '불편화 상수표')  index = N
_CAP_TABLE = {
    #  N :   (d2,      d3,      d4)
    1:  (1.000, 0.8200, 1.000),
    2:  (1.128, 0.8525, 0.954),
    3:  (1.693, 0.8884, 1.588),
    4:  (2.059, 0.8794, 1.978),
    5:  (2.326, 0.8641, 2.257),
    6:  (2.534, 0.8480, 2.472),
    7:  (2.704, 0.8332, 2.645),
    8:  (2.847, 0.8198, 2.791),
    9:  (2.970, 0.8078, 2.915),
    10: (3.078, 0.7971, 3.024),
    11: (3.173, 0.7873, 3.121),
    12: (3.258, 0.7785, 3.207),
    13: (3.336, 0.7704, 3.285),
    14: (3.407, 0.7630, 3.356),
    15: (3.472, 0.7562, 3.422),
    16: (3.532, 0.7499, 3.482),
    17: (3.588, 0.7441, 3.538),
    18: (3.640, 0.7386, 3.591),
    19: (3.689, 0.7335, 3.640),
    20: (3.735, 0.7287, 3.686),
    21: (3.778, 0.7242, 3.730),
    22: (3.819, 0.7199, 3.771),
    23: (3.858, 0.7159, 3.811),
    24: (3.895, 0.7121, 3.847),
    25: (3.931, 0.7084, 3.883),
}

# 계량형 관리도용 계수표 (스마트제조 09, '수식계산에 사용되는 불편화 계수') index = m
_CHART_TABLE = {
    #  m :  (A2,    A3,    d2,    D3,    D4,    B3,    B4)
    2:  (1.880, 2.659, 1.128, 0.000, 3.267, 0.000, 3.267),
    3:  (1.023, 1.954, 1.693, 0.000, 2.574, 0.000, 2.568),
    4:  (0.729, 1.628, 2.059, 0.000, 2.282, 0.000, 2.266),
    5:  (0.577, 1.427, 2.326, 0.000, 2.114, 0.000, 2.089),
    6:  (0.483, 1.287, 2.534, 0.000, 2.004, 0.030, 1.970),
    7:  (0.419, 1.182, 2.704, 0.076, 1.924, 0.118, 1.882),
    8:  (0.373, 1.099, 2.847, 0.136, 1.864, 0.185, 1.815),
    9:  (0.337, 1.032, 2.970, 0.184, 1.816, 0.239, 1.761),
    10: (0.308, 0.975, 3.078, 0.223, 1.777, 0.284, 1.716),
    11: (0.285, 0.927, 3.173, 0.256, 1.744, 0.321, 1.679),
    12: (0.266, 0.886, 3.258, 0.283, 1.717, 0.354, 1.646),
    13: (0.249, 0.850, 3.336, 0.307, 1.693, 0.382, 1.618),
    14: (0.235, 0.817, 3.407, 0.328, 1.672, 0.406, 1.594),
    15: (0.223, 0.789, 3.472, 0.347, 1.653, 0.428, 1.572),
    16: (0.212, 0.763, 3.532, 0.363, 1.637, 0.448, 1.552),
    17: (0.203, 0.739, 3.588, 0.378, 1.622, 0.466, 1.534),
    18: (0.194, 0.718, 3.640, 0.391, 1.608, 0.482, 1.518),
    19: (0.187, 0.698, 3.689, 0.403, 1.597, 0.497, 1.503),
    20: (0.180, 0.680, 3.735, 0.415, 1.585, 0.510, 1.490),
    21: (0.173, 0.663, 3.778, 0.425, 1.575, 0.523, 1.477),
    22: (0.167, 0.647, 3.819, 0.434, 1.566, 0.534, 1.466),
    23: (0.162, 0.633, 3.858, 0.443, 1.557, 0.545, 1.455),
    24: (0.157, 0.619, 3.895, 0.451, 1.548, 0.555, 1.445),
    25: (0.153, 0.606, 3.931, 0.459, 1.541, 0.565, 1.435),
}

_CHART_COLS = {"A2": 0, "A3": 1, "d2": 2, "D3": 3, "D4": 4, "B3": 5, "B4": 6}


def c4(n: int) -> float:
    """불편화 상수 c4(n). 강의록과 동일하게 감마함수로 직접 계산."""
    n = int(n)
    if n < 2:
        return np.nan
    return (np.sqrt(2) / np.sqrt(n - 1)) * (gamma(n / 2) / gamma((n - 1) / 2))


def cap_const(name: str, n: int) -> float:
    """공정능력분석용 상수 (d2, d3, d4, c4). 표에 없으면 근사식 사용."""
    n = int(n)
    if name == "c4":
        return c4(n)
    idx = {"d2": 0, "d3": 1, "d4": 2}[name]
    if n in _CAP_TABLE:
        return _CAP_TABLE[n][idx]
    # 표 밖(n>25): 강의록 근사식
    if name == "d2":
        return 3.4873 + 0.0250141 * n - 0.00009823 * n ** 2
    if name == "d3":
        return 0.80818 - 0.051871 * n + 0.00005098 * n ** 2 - 0.00000019 * n ** 3
    if name == "d4":
        return 2.88606 + 0.051313 * n - 0.00049243 * n ** 2 + 0.00000188 * n ** 3
    return np.nan


def chart_const(name: str, m: int) -> float:
    """계량형 관리도용 계수 (A2, A3, d2, D3, D4, B3, B4)."""
    m = int(m)
    col = _CHART_COLS[name]
    if m in _CHART_TABLE:
        return _CHART_TABLE[m][col]
    m = max(2, min(25, m))  # 표 밖이면 경계값
    return _CHART_TABLE[m][col]


# ──────────────────────────────────────────────────────────────────────────
# 2. 데이터 생성 (강의록 generate_data / generate_value_data / generate_count_data)
# ──────────────────────────────────────────────────────────────────────────

def generate_value_data(var_name="value", target=0.0, tolerance=0.1,
                        sg_name="subgroup", num_sg=5, sg_size=30, sg_std=1.0,
                        mean_shift=(0.0, 0.0), seed=42):
    """계량형(연속) 데이터 생성. 강의록 generate_data 와 동일 구조.
    반환: (df[sg_name, var_name], LSL, USL)"""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(num_sg):
        shift = rng.uniform(mean_shift[0], mean_shift[1])
        vals = rng.normal(loc=target + shift, scale=sg_std, size=sg_size)
        frames.append(pd.DataFrame({sg_name: f"{sg_name}_{i+1}", var_name: vals}))
    df = pd.concat(frames, ignore_index=True)
    LSL = target - tolerance
    USL = target + tolerance
    return df, LSL, USL


def generate_count_data(var_name="Defectives", sg_name="Lot",
                        num_sg=20, sg_size=200, p=0.02, sg_size_variation=0, seed=42):
    """계수형 데이터 생성. 반환: df[sg_name, sample_size, var_name]"""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(num_sg):
        n_i = sg_size + rng.integers(-sg_size_variation, sg_size_variation + 1) if sg_size_variation > 0 else sg_size
        n_i = int(max(1, n_i))
        cnt = rng.binomial(n=n_i, p=p)
        frames.append(pd.DataFrame({sg_name: [i + 1], "sample_size": [n_i], var_name: [cnt]}))
    return pd.concat(frames, ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────
# 3. 정규성 검정 / Box-Cox
# ──────────────────────────────────────────────────────────────────────────

def normality_test(x: np.ndarray):
    """Shapiro-Wilk 정규성 검정. 반환: dict(stat, p, normal)"""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    stat, p = shapiro(x)
    return {"stat": float(stat), "p": float(p), "normal": bool(p >= 0.05), "n": len(x)}


def qq_data(x: np.ndarray):
    """Q-Q plot 좌표 (이론분위수, 표본분위수) + 회귀선 파라미터."""
    z = (np.asarray(x, dtype=float) - np.nanmean(x)) / np.nanstd(x, ddof=1)
    (osm, osr), (slope, intercept, r) = probplot(z, dist="norm")
    return osm, osr, slope, intercept, r


def boxcox_transform(x: np.ndarray):
    """양수 데이터에 Box-Cox 변환. 반환: (변환데이터, lambda)"""
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        shift = abs(x.min()) + 1.0
        x = x + shift
    else:
        shift = 0.0
    xt, lam = boxcox(x)
    return xt, float(lam), shift


# ──────────────────────────────────────────────────────────────────────────
# 4. 공정능력지수 (강의록 process_capability)
# ──────────────────────────────────────────────────────────────────────────

def process_capability(df: pd.DataFrame, sg_col: str, var_col: str, LSL: float, USL: float):
    """Cp, Cpk, Pp, Ppk 계산. 강의록 수식 그대로.

    sigma_within  = s_p / c4(d),   s_p = sqrt( ΣΣ(xij - xi_bar)^2 / Σ(ni-1) ),  d = Σ(ni-1)+1
    sigma_overall = s   / c4(n),   s   = sqrt( ΣΣ(xij - x_bar_bar)^2 / (n-1) )
    """
    data = df[[sg_col, var_col]].dropna()
    groups = data.groupby(sg_col)[var_col]

    n = len(data)                       # 전체 표본 크기
    k = groups.ngroups                  # 부분군 수
    x_bar = data[var_col].mean()        # 전체 평균

    # ---- 군내변동(within): 합동표준편차 s_p (불균형 부분군도 지원) ----
    ss_within = 0.0
    dof_within = 0
    for _, g in groups:
        gi = g.values
        ss_within += np.sum((gi - gi.mean()) ** 2)
        dof_within += (len(gi) - 1)
    if dof_within > 0:
        s_p = np.sqrt(ss_within / dof_within)
        d = dof_within + 1
        sigma_within = s_p / c4(d)
    else:
        # 부분군 크기 1 → 이동범위(MR) 기반
        s_p, d = np.nan, np.nan
        sigma_within = _sigma_within_mr(data[var_col].values)

    # ---- 전체변동(overall) ----
    sigma_hat = data[var_col].std(ddof=1)
    sigma_overall = sigma_hat / c4(n)

    Cp = (USL - LSL) / (6 * sigma_within)
    Cpk = min((USL - x_bar) / (3 * sigma_within), (x_bar - LSL) / (3 * sigma_within))
    Pp = (USL - LSL) / (6 * sigma_overall)
    Ppk = min((USL - x_bar) / (3 * sigma_overall), (x_bar - LSL) / (3 * sigma_overall))

    return {
        "Cp": float(Cp), "Cpk": float(Cpk), "Pp": float(Pp), "Ppk": float(Ppk),
        "x_bar": float(x_bar), "n": int(n), "k": int(k),
        "sigma_within": float(sigma_within), "sigma_overall": float(sigma_overall),
        "s_p": float(s_p) if not np.isnan(s_p) else None,
        "sigma_hat": float(sigma_hat),
        "LSL": float(LSL), "USL": float(USL),
    }


def _sigma_within_mr(x: np.ndarray, w: int = 2):
    """부분군 크기 1일 때 이동범위 기반 sigma_within = MR_bar / d2(w)."""
    x = np.asarray(x, dtype=float)
    mr = np.array([np.ptp(x[i:i + w]) for i in range(len(x) - w + 1)])
    return mr.mean() / cap_const("d2", w)


# 공정능력 판정표 (스마트제조 08, '공정능력의 판정')
def capability_grade(cp: float):
    """Cp(or Cpk) 값으로 등급/판정/시정조치 반환."""
    if cp >= 1.67:
        return dict(grade=0, sigma="±5σ", level="매우 충분", color="#1565C0",
                    action="들쭉날쭉해도 걱정할 필요 없음. 비용절감이나 관리 간소화를 생각하도록 함.")
    if cp >= 1.33:
        return dict(grade=1, sigma="±4σ", level="충분", color="#2E7D32",
                    action="아주 이상적인 공정상황이므로 현재 상태를 유지함.")
    if cp >= 1.00:
        return dict(grade=2, sigma="±3σ", level="충분하지 않지만 괜찮음", color="#F9A825",
                    action="공정관리를 확실하게 하여 관리상태 유지. Cp가 1에 가까워지면 불량발생 가능성 주의.")
    if cp >= 0.67:
        return dict(grade=3, sigma="±2σ", level="모자람", color="#EF6C00",
                    action="불량품이 생기고 있음. 전체 선별, 공정의 개선·관리가 필요.")
    return dict(grade=4, sigma="±1σ", level="매우 부족", color="#C62828",
                action="품질이 전혀 만족스럽지 않음. 긴급 대책 필요, 규격값 재검토도 해야 함.")


def dpmo_from_capability(cpk: float, x_bar: float, sigma: float, LSL: float, USL: float):
    """Cpk(치우침 포함) 기반 예상 불량률(ppm)·수율·시그마수준 추정."""
    z_u = (USL - x_bar) / sigma
    z_l = (x_bar - LSL) / sigma
    p_defect = norm.sf(z_u) + norm.cdf(-z_l)   # 양측 규격 이탈 확률
    ppm = p_defect * 1_000_000
    yield_pct = (1 - p_defect) * 100
    sigma_level = 3 * cpk + 1.5                 # 통상적 시그마수준(1.5σ shift 가정)
    return {"ppm": float(ppm), "yield": float(yield_pct), "sigma_level": float(sigma_level)}


# ──────────────────────────────────────────────────────────────────────────
# 5. 계량형 관리도 (강의록 generate_value_chart)
# ──────────────────────────────────────────────────────────────────────────

def variable_control_chart(df: pd.DataFrame, sg_col: str, var_col: str,
                           chart_type="Xbar-R", window=3):
    """계량형 관리도 데이터 생성. 반환: dict(name -> DataFrame[point, CL, LCL, UCL])."""
    if chart_type in ("Xbar-R", "Xbar-S"):
        g = df.groupby(sg_col)[var_col]
        xbar = g.mean()
        n_i = g.count()
        m = int(n_i.mode().iloc[0])
        xbar_bar = xbar.mean()
        idx = xbar.index

        if chart_type == "Xbar-R":
            R = g.max() - g.min()
            R_bar = R.mean()
            A2, D3, D4 = chart_const("A2", m), chart_const("D3", m), chart_const("D4", m)
            xbar_chart = pd.DataFrame({
                "point": xbar.values, "CL": xbar_bar,
                "LCL": xbar_bar - A2 * R_bar, "UCL": xbar_bar + A2 * R_bar}, index=idx)
            r_chart = pd.DataFrame({
                "point": R.values, "CL": R_bar,
                "LCL": D3 * R_bar, "UCL": D4 * R_bar}, index=idx)
            return {"Xbar": xbar_chart, "R": r_chart}
        else:  # Xbar-S
            s = g.std(ddof=1)
            s_bar = s.mean()
            A3, B3, B4 = chart_const("A3", m), chart_const("B3", m), chart_const("B4", m)
            xbar_chart = pd.DataFrame({
                "point": xbar.values, "CL": xbar_bar,
                "LCL": xbar_bar - A3 * s_bar, "UCL": xbar_bar + A3 * s_bar}, index=idx)
            s_chart = pd.DataFrame({
                "point": s.values, "CL": s_bar,
                "LCL": B3 * s_bar, "UCL": B4 * s_bar}, index=idx)
            return {"Xbar": xbar_chart, "s": s_chart}

    elif chart_type == "I-MR":
        w = window
        x = df[var_col].reset_index(drop=True)
        idx = pd.Index(range(1, len(x) + 1), name=sg_col)
        xbar = x.mean()
        MR = x.rolling(window=w).apply(lambda a: a.max() - a.min(), raw=True)
        MR_bar = MR[w - 1:].mean()
        d2 = cap_const("d2", w)
        D3, D4 = chart_const("D3", w), chart_const("D4", w)
        i_chart = pd.DataFrame({
            "point": x.values, "CL": xbar,
            "LCL": xbar - 3 * MR_bar / d2, "UCL": xbar + 3 * MR_bar / d2}, index=idx)
        mr_chart = pd.DataFrame({
            "point": MR.values, "CL": MR_bar,
            "LCL": D3 * MR_bar, "UCL": D4 * MR_bar}, index=idx)
        return {"I": i_chart, "MR": mr_chart}

    return None


# ──────────────────────────────────────────────────────────────────────────
# 6. 계수형 관리도 (강의록 generate_count_chart)
# ──────────────────────────────────────────────────────────────────────────

def count_control_chart(df: pd.DataFrame, sg_col: str, size_col: str, var_col: str,
                        chart_type="NP"):
    """계수형 관리도 (P, NP, C, U). 반환: dict(name -> DataFrame)."""
    data = df.set_index(sg_col)
    n_i = data[size_col]
    v = data[var_col]
    idx = data.index

    if chart_type == "NP":
        np_bar = v.sum() / len(n_i)
        p_bar = v.sum() / n_i.sum()
        chart = pd.DataFrame({
            "point": v.values, "CL": np_bar,
            "LCL": np_bar - 3 * np.sqrt(np_bar * (1 - p_bar)),
            "UCL": np_bar + 3 * np.sqrt(np_bar * (1 - p_bar))}, index=idx)
        return {"NP": chart}

    if chart_type == "P":
        p_bar = v.sum() / n_i.sum()
        chart = pd.DataFrame({
            "point": (v / n_i).values, "CL": p_bar,
            "LCL": (p_bar - 3 * np.sqrt(p_bar * (1 - p_bar) / n_i)).values,
            "UCL": (p_bar + 3 * np.sqrt(p_bar * (1 - p_bar) / n_i)).values}, index=idx)
        return {"P": chart}

    if chart_type == "C":
        c_bar = v.mean()
        chart = pd.DataFrame({
            "point": v.values, "CL": c_bar,
            "LCL": c_bar - 3 * np.sqrt(c_bar),
            "UCL": c_bar + 3 * np.sqrt(c_bar)}, index=idx)
        return {"C": chart}

    if chart_type == "U":
        u_bar = v.sum() / n_i.sum()
        chart = pd.DataFrame({
            "point": (v / n_i).values, "CL": u_bar,
            "LCL": (u_bar - 3 * np.sqrt(u_bar / n_i)).values,
            "UCL": (u_bar + 3 * np.sqrt(u_bar / n_i)).values}, index=idx)
        return {"U": chart}

    return None


# ──────────────────────────────────────────────────────────────────────────
# 7. 관리도 선택 추천 (강의록 'Choose Appropriate Control Chart' 의사결정나무)
# ──────────────────────────────────────────────────────────────────────────

def recommend_chart(data_type: str, subgroup_size: int = None, attr_type: str = None):
    """data_type: 'continuous' | 'attribute'
       attr_type : 'defects'(결점) | 'defectives'(불량)"""
    if data_type == "continuous":
        if subgroup_size == 1:
            return "I-MR", "부분군 크기 1 → 개별·이동범위(I-MR) 관리도"
        if subgroup_size is not None and subgroup_size <= 9:
            return "Xbar-R", f"부분군 크기 {subgroup_size}(2~9) → 평균·범위(Xbar-R) 관리도"
        return "Xbar-S", "부분군 크기 10 이상 → 평균·표준편차(Xbar-S) 관리도"
    else:
        if attr_type == "defects":
            return "C / U", "결점수(Defects) → C(동일표본) 또는 U(가변표본) 관리도"
        return "NP / P", "불량(Defectives) → NP(동일표본) 또는 P(가변표본) 관리도"


# ──────────────────────────────────────────────────────────────────────────
# 8. Nelson's Rules 8종 이상탐지 (강의록 'Nelson's Rule')
# ──────────────────────────────────────────────────────────────────────────

NELSON_DESC = {
    1: "Rule 1: 1점이 중심선에서 3σ를 벗어남 (관리한계 이탈)",
    2: "Rule 2: 연속 9점이 중심선 한쪽에 존재",
    3: "Rule 3: 연속 6점이 계속 증가 또는 감소(추세)",
    4: "Rule 4: 연속 14점이 교대로 진동",
    5: "Rule 5: 연속 3점 중 2점이 같은 방향 2σ 밖",
    6: "Rule 6: 연속 5점 중 4점이 같은 방향 1σ 밖",
    7: "Rule 7: 연속 15점이 모두 ±1σ 이내(과소산포)",
    8: "Rule 8: 연속 8점이 모두 ±1σ 밖(양방향)",
}


def nelson_rules(points: np.ndarray, CL: float, sigma: float):
    """Nelson's Rules 8종 검사. 반환: dict(rule_no -> 위반 인덱스 리스트(0-based))."""
    x = np.asarray(points, dtype=float)
    n = len(x)
    cl, sd = CL, sigma
    if sd <= 0 or np.isnan(sd):
        return {}
    res = {i: [] for i in range(1, 9)}

    # Rule 1: |x-CL| > 3σ
    for i in range(n):
        if abs(x[i] - cl) > 3 * sd:
            res[1].append(i)

    # Rule 2: 9점 연속 같은 쪽
    for i in range(n - 8):
        seg = x[i:i + 9]
        if np.all(seg > cl) or np.all(seg < cl):
            res[2].extend(range(i, i + 9))

    # Rule 3: 6점 연속 증가/감소
    for i in range(n - 5):
        seg = x[i:i + 6]
        if np.all(np.diff(seg) > 0) or np.all(np.diff(seg) < 0):
            res[3].extend(range(i, i + 6))

    # Rule 4: 14점 연속 교대 진동
    for i in range(n - 13):
        seg = x[i:i + 14]
        d = np.diff(seg)
        if np.all(d != 0) and np.all(np.sign(d[:-1]) != np.sign(d[1:])):
            res[4].extend(range(i, i + 14))

    # Rule 5: 3점 중 2점이 같은 방향 2σ 밖
    for i in range(n - 2):
        seg = x[i:i + 3]
        up = np.sum(seg > cl + 2 * sd)
        dn = np.sum(seg < cl - 2 * sd)
        if up >= 2 or dn >= 2:
            for j in range(i, i + 3):
                if x[j] > cl + 2 * sd or x[j] < cl - 2 * sd:
                    res[5].append(j)

    # Rule 6: 5점 중 4점이 같은 방향 1σ 밖
    for i in range(n - 4):
        seg = x[i:i + 5]
        up = np.sum(seg > cl + sd)
        dn = np.sum(seg < cl - sd)
        if up >= 4 or dn >= 4:
            for j in range(i, i + 5):
                if x[j] > cl + sd or x[j] < cl - sd:
                    res[6].append(j)

    # Rule 7: 15점 연속 ±1σ 이내
    for i in range(n - 14):
        seg = x[i:i + 15]
        if np.all(np.abs(seg - cl) < sd):
            res[7].extend(range(i, i + 15))

    # Rule 8: 8점 연속 모두 ±1σ 밖
    for i in range(n - 7):
        seg = x[i:i + 8]
        if np.all(np.abs(seg - cl) > sd):
            res[8].extend(range(i, i + 8))

    return {k: sorted(set(v)) for k, v in res.items() if v}


def estimate_sigma_from_chart(chart: pd.DataFrame):
    """관리도 한 개에서 σ 추정 = (UCL - CL) / 3."""
    return (chart["UCL"].iloc[0] - chart["CL"].iloc[0]) / 3.0


# ──────────────────────────────────────────────────────────────────────────
# 9. 관리도 재작성 (이상 부분군 반복 제거)
# ──────────────────────────────────────────────────────────────────────────

def recreate_control_chart(df, sg_col, var_col, chart_type="Xbar-R", window=3, max_iter=10):
    """UCL/LCL 이탈 부분군을 반복 제거하며 관리한계 재계산.
    반환: list of dict(iter, charts, ooc, removed, n_groups)"""
    work = df.copy()
    history = []
    primary = {"Xbar-R": "Xbar", "Xbar-S": "Xbar", "I-MR": "I"}[chart_type]

    for it in range(1, max_iter + 1):
        charts = variable_control_chart(work, sg_col, var_col, chart_type, window)
        pchart = charts[primary]
        ooc_mask = (pchart["point"] > pchart["UCL"]) | (pchart["point"] < pchart["LCL"])
        ooc_idx = list(pchart.index[ooc_mask.values])

        history.append({
            "iter": it, "charts": charts, "ooc": ooc_idx,
            "n_groups": pchart.shape[0],
        })
        if not ooc_idx or chart_type == "I-MR":
            # I-MR은 부분군 개념이 약해 1회만 (개별값 제거는 의미가 다름)
            break
        # 이상 부분군 제거
        work = work[~work[sg_col].isin(ooc_idx)].copy()
        if work.groupby(sg_col).ngroups < 2:
            break

    return history
