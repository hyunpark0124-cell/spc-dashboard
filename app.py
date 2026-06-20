"""
스마트 공정 모니터링 대시보드  (SPC + 공정능력분석)
홍익대 스마트제조 강의록(08 공정능력분석 / 09 통계적공정관리) 기반 웹앱.

실행:  streamlit run app.py
"""

import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.stats import norm
import streamlit as st

import spc_core as sc

# ──────────────────────────────────────────────────────────────────────────
#  페이지 설정 & 스타일
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="스마트 공정 모니터링 대시보드",
                   page_icon="🏭", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1300px; }
/* 헤더 배너 */
.hero {
  background: linear-gradient(120deg, #0F766E 0%, #0EA5A4 45%, #14B8A6 100%);
  border-radius: 18px; padding: 22px 28px; color: #fff; margin-bottom: 14px;
  box-shadow: 0 10px 30px -12px rgba(13,148,136,.55);
}
.hero h1 { margin: 0; font-size: 1.55rem; font-weight: 800; letter-spacing: -.5px; }
.hero p  { margin: 6px 0 0; opacity: .92; font-size: .92rem; }
/* KPI 카드 */
.kpi {
  background:#fff; border-radius:16px; padding:16px 18px; height:100%;
  border:1px solid #E2E8F0; border-left:6px solid var(--kc,#0EA5A4);
  box-shadow:0 4px 14px -8px rgba(15,23,42,.18);
}
.kpi .lab { font-size:.78rem; color:#64748B; font-weight:600; letter-spacing:.3px; }
.kpi .val { font-size:1.9rem; font-weight:800; line-height:1.1; color:#0F172A; }
.kpi .sub { font-size:.74rem; color:#94A3B8; margin-top:2px; }
.badge {
  display:inline-block; padding:4px 12px; border-radius:999px; color:#fff;
  font-weight:700; font-size:.82rem;
}
.note { background:#F0FDFA; border:1px solid #99F6E4; border-radius:12px;
        padding:12px 16px; font-size:.86rem; color:#134E4A; }
.rulehit { background:#FEF2F2; border:1px solid #FECACA; border-radius:10px;
           padding:8px 12px; margin:4px 0; font-size:.84rem; color:#991B1B; }
.okbox { background:#F0FDF4; border:1px solid #BBF7D0; border-radius:10px;
         padding:10px 14px; font-size:.86rem; color:#166534; }
[data-testid="stMetricValue"] { font-size:1.5rem; }
</style>
""", unsafe_allow_html=True)

C_POINT, C_CL, C_UCL, C_LCL = "#2563EB", "#16A34A", "#DB2777", "#DC2626"


# ──────────────────────────────────────────────────────────────────────────
#  시각화 헬퍼
# ──────────────────────────────────────────────────────────────────────────
def gauge(value, title, target_good=1.33):
    v = max(0, min(value, 2.5))
    color = "#DC2626" if value < 1.0 else "#F59E0B" if value < 1.33 else "#16A34A"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(value, 3),
        title={"text": title, "font": {"size": 14}},
        number={"font": {"size": 26}},
        gauge={
            "axis": {"range": [0, 2.5], "tickvals": [0, 0.67, 1.0, 1.33, 1.67, 2.5]},
            "bar": {"color": color, "thickness": 0.28},
            "steps": [
                {"range": [0, 0.67], "color": "#FEE2E2"},
                {"range": [0.67, 1.0], "color": "#FFEDD5"},
                {"range": [1.0, 1.33], "color": "#FEF9C3"},
                {"range": [1.33, 1.67], "color": "#DCFCE7"},
                {"range": [1.67, 2.5], "color": "#CCFBF1"},
            ],
            "threshold": {"line": {"color": "#0F172A", "width": 3},
                          "thickness": 0.8, "value": target_good},
        }))
    fig.update_layout(height=200, margin=dict(l=12, r=12, t=42, b=8))
    return fig


def plot_capability(values, res, target=None):
    x = np.asarray(values, dtype=float)
    LSL, USL = res["LSL"], res["USL"]
    fig = make_subplots(rows=2, cols=1, row_heights=[0.22, 0.78], vertical_spacing=0.03,
                        shared_xaxes=True)
    fig.add_trace(go.Box(x=x, name="", marker_color="#0EA5A4",
                         boxpoints="outliers", showlegend=False), row=1, col=1)
    fig.add_trace(go.Histogram(x=x, nbinsx=22, histnorm="probability density",
                               marker=dict(color="#5EEAD4", line=dict(color="#0F766E", width=.5)),
                               opacity=.75, name="데이터", showlegend=False), row=2, col=1)
    xs = np.linspace(min(x.min(), LSL), max(x.max(), USL), 400)
    fig.add_trace(go.Scatter(x=xs, y=norm.pdf(xs, x.mean(), x.std(ddof=1)),
                             mode="lines", line=dict(color="#0F766E", width=2.5),
                             name="정규근사", showlegend=False), row=2, col=1)
    for val, name, col in [(LSL, "LSL", C_LCL), (USL, "USL", C_UCL)]:
        fig.add_vline(x=val, line=dict(color=col, width=2, dash="dash"),
                      annotation_text=name, annotation_position="top")
    if target is not None:
        fig.add_vline(x=target, line=dict(color="#64748B", width=1.5, dash="dot"),
                      annotation_text="Target", annotation_position="bottom")
    fig.add_vline(x=x.mean(), line=dict(color="#0EA5A4", width=2),
                  annotation_text="μ", annotation_position="bottom")
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=20, b=10),
                      bargap=.02, plot_bgcolor="#fff", paper_bgcolor="#fff")
    fig.update_yaxes(visible=False, row=1, col=1)
    return fig


def plot_qq(values):
    osm, osr, slope, intercept, r = sc.qq_data(values)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers",
                             marker=dict(color="#2563EB", size=6, opacity=.7), name="표본"))
    line_x = np.array([osm.min(), osm.max()])
    fig.add_trace(go.Scatter(x=line_x, y=line_x, mode="lines",
                             line=dict(color="#DC2626", width=2), name="기준선 y=x"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"Q-Q Plot  (R²={r**2:.4f})",
                      xaxis_title="이론 분위수", yaxis_title="표본 분위수",
                      plot_bgcolor="#fff", paper_bgcolor="#fff",
                      legend=dict(orientation="h", y=1.12))
    return fig


def _add_chart_traces(fig, chart, name, row, nelson=None):
    idx = chart.index.astype(str)
    pts = chart["point"].values
    fig.add_trace(go.Scatter(x=idx, y=pts, mode="lines+markers",
                             line=dict(color=C_POINT, width=1.8),
                             marker=dict(size=7, color=C_POINT),
                             name=name, showlegend=False), row=row, col=1)
    fig.add_trace(go.Scatter(x=idx, y=chart["CL"], mode="lines",
                             line=dict(color=C_CL, width=1.6, dash="dashdot"),
                             name="CL", showlegend=False), row=row, col=1)
    fig.add_trace(go.Scatter(x=idx, y=chart["UCL"], mode="lines",
                             line=dict(color=C_UCL, width=1.4, dash="dot"),
                             name="UCL", showlegend=False), row=row, col=1)
    fig.add_trace(go.Scatter(x=idx, y=chart["LCL"], mode="lines",
                             line=dict(color=C_LCL, width=1.4, dash="dot"),
                             name="LCL", showlegend=False), row=row, col=1)
    # 관리한계 이탈점 강조(빨강 X)
    ucl, lcl = chart["UCL"].values, chart["LCL"].values
    ooc = (pts > ucl) | (pts < lcl)
    if ooc.any():
        fig.add_trace(go.Scatter(x=idx[ooc], y=pts[ooc], mode="markers",
                                 marker=dict(size=13, color="#DC2626", symbol="x",
                                             line=dict(width=2)),
                                 name="이탈", showlegend=False), row=row, col=1)
    # Nelson 위반점(주황 원)
    if nelson:
        hit = sorted({i for v in nelson.values() for i in v})
        if hit:
            fig.add_trace(go.Scatter(x=idx[hit], y=pts[hit], mode="markers",
                                     marker=dict(size=15, color="rgba(245,158,11,0)",
                                                 line=dict(color="#F59E0B", width=2.5)),
                                     name="Nelson", showlegend=False), row=row, col=1)
    yr = chart["CL"].iloc[0]
    for lab, col, ypos in [("UCL", C_UCL, ucl[-1]), ("CL", C_CL, yr), ("LCL", C_LCL, lcl[-1])]:
        fig.add_annotation(x=idx[-1], y=ypos, text=f"{lab}={ypos:.3f}", showarrow=False,
                           font=dict(color=col, size=10), xshift=42, row=row, col=1)


def plot_control_chart(charts, title, nelson_map=None):
    names = list(charts.keys())
    fig = make_subplots(rows=len(names), cols=1, shared_xaxes=False,
                        vertical_spacing=0.14,
                        subplot_titles=[f"{n} chart" for n in names])
    for i, n in enumerate(names):
        nel = nelson_map.get(n) if nelson_map else None
        _add_chart_traces(fig, charts[n], n, i + 1, nel)
        fig.update_yaxes(title_text=n, row=i + 1, col=1)
    fig.update_layout(height=210 * len(names) + 60, margin=dict(l=10, r=60, t=50, b=10),
                      title=title, plot_bgcolor="#fff", paper_bgcolor="#fff")
    return fig


def kpi_card(label, value, sub, color):
    st.markdown(
        f'<div class="kpi" style="--kc:{color}"><div class="lab">{label}</div>'
        f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────
#  사이드바 — 데이터 입력
# ──────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("### ⚙️ 데이터 & 설정")
mode = st.sidebar.radio("분석 유형", ["계량형 (공정능력 + 관리도)", "계수형 (관리도)"], index=0, key="m_mode")
is_variable = mode.startswith("계량형")

source = st.sidebar.radio("데이터 소스", ["📦 샘플 데이터 생성", "📁 CSV 업로드"], index=0, key="m_source")

df = None
sg_col = var_col = size_col = None
LSL = USL = target = None
attr_kind = None

if source.startswith("📦"):
    st.sidebar.markdown("#### 시뮬레이션 파라미터")
    if is_variable:
        var_col = st.sidebar.text_input("측정 특성명", "Thickness")
        sg_col = "Lot"
        target = st.sidebar.number_input("목표값(target)", value=40.0, step=0.5)
        tol = st.sidebar.number_input("허용오차(±tolerance)", value=2.0, step=0.1, min_value=0.1)
        num_sg = st.sidebar.slider("부분군 수", 5, 50, 30)
        sg_size = st.sidebar.slider("부분군 크기", 1, 15, 5,
                                    help="1이면 I-MR, 2~9면 Xbar-R, 10+면 Xbar-S가 추천됩니다")
        sg_std = st.sidebar.number_input("부분군 표준편차", value=2.0, step=0.1, min_value=0.01)
        ms = st.sidebar.slider("군간 평균이동 범위", 0.0, 5.0, 0.0, 0.5)
        seed = st.sidebar.number_input("랜덤 시드", value=42, step=1)
        df, LSL, USL = sc.generate_value_data(var_col, target, tol, sg_col,
                                              num_sg, sg_size, sg_std, (-ms, ms), int(seed))
    else:
        var_col, sg_col, size_col = "Defectives", "Lot", "sample_size"
        attr_kind = st.sidebar.radio("계수 유형", ["불량(Defectives)", "결점(Defects)"], key="m_attr")
        num_sg = st.sidebar.slider("부분군 수", 10, 60, 30)
        sg_size = st.sidebar.slider("부분군 표본 크기", 50, 1000, 300, 50)
        p = st.sidebar.number_input("발생 확률 p", value=0.02, step=0.005, format="%.3f")
        var_sz = st.sidebar.slider("표본 크기 변동", 0, 200, 0, 10,
                                   help=">0 이면 P/U(가변표본), =0 이면 NP/C(동일표본)")
        seed = st.sidebar.number_input("랜덤 시드", value=42, step=1)
        df = sc.generate_count_data(var_col, sg_col, num_sg, sg_size, p, var_sz, int(seed))
else:
    up = st.sidebar.file_uploader("CSV 파일 업로드", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        st.sidebar.success(f"{df.shape[0]}행 × {df.shape[1]}열 로드됨")
        cols = list(df.columns)
        sg_col = st.sidebar.selectbox("부분군(Subgroup) 열", cols, index=0)
        if is_variable:
            var_col = st.sidebar.selectbox("측정값 열", cols, index=min(1, len(cols) - 1))
            c1, c2 = st.sidebar.columns(2)
            LSL = c1.number_input("LSL", value=float(np.floor(df[var_col].min())))
            USL = c2.number_input("USL", value=float(np.ceil(df[var_col].max())))
            target = (LSL + USL) / 2
        else:
            size_col = st.sidebar.selectbox("표본 크기 열", cols, index=min(1, len(cols) - 1))
            var_col = st.sidebar.selectbox("불량/결점 수 열", cols, index=min(2, len(cols) - 1))
            attr_kind = st.sidebar.radio("계수 유형", ["불량(Defectives)", "결점(Defects)"], key="m_attr2")
    else:
        st.sidebar.info("CSV를 업로드하거나 샘플 데이터를 사용하세요.")

st.sidebar.markdown("---")
st.sidebar.caption("📚 홍익대 스마트제조 · 공정능력분석 + 통계적공정관리 강의록 기반")


# ──────────────────────────────────────────────────────────────────────────
#  헤더
# ──────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🏭 스마트 공정 모니터링 대시보드</h1>
  <p>공정능력분석(Cp·Cpk·Pp·Ppk) + 통계적공정관리(SPC) · 데이터를 바꾸면 모든 분석이 실시간 재계산됩니다.</p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.info("👈 왼쪽 사이드바에서 데이터를 생성하거나 업로드하면 분석이 시작됩니다.")
    st.stop()


# ──────────────────────────────────────────────────────────────────────────
#  계량형 분석
# ──────────────────────────────────────────────────────────────────────────
if is_variable:
    values = df[var_col].values
    res = sc.process_capability(df, sg_col, var_col, LSL, USL)
    norm_res = sc.normality_test(values)
    sub_size = int(df.groupby(sg_col).size().mode().iloc[0])
    rec_type, rec_reason = sc.recommend_chart("continuous", sub_size)

    tabs = st.tabs(["📊 개요", "🔬 공정능력", "📈 정규성", "🎛️ 관리도(SPC)",
                    "🚨 Nelson 이상탐지", "🔄 관리도 재작성", "🧪 What-if"])

    # ── 개요 ──
    with tabs[0]:
        grade = sc.capability_grade(res["Cpk"])
        dp = sc.dpmo_from_capability(res["Cpk"], res["x_bar"], res["sigma_within"], LSL, USL)
        cols = st.columns(4)
        with cols[0]: kpi_card("Cp (단기·산포)", f"{res['Cp']:.3f}", "규격폭 / 6σ_within", "#0EA5A4")
        with cols[1]: kpi_card("Cpk (단기·치우침)", f"{res['Cpk']:.3f}", grade["sigma"], grade["color"])
        with cols[2]: kpi_card("Pp (장기·산포)", f"{res['Pp']:.3f}", "규격폭 / 6σ_overall", "#0EA5A4")
        with cols[3]: kpi_card("Ppk (장기·치우침)", f"{res['Ppk']:.3f}", "전체변동 반영", "#6366F1")

        st.markdown("")
        c1, c2 = st.columns([1.05, 1])
        with c1:
            st.markdown("##### 공정능력 종합 판정")
            st.markdown(
                f'<span class="badge" style="background:{grade["color"]}">'
                f'등급 {grade["grade"]} · {grade["level"]} ({grade["sigma"]})</span>',
                unsafe_allow_html=True)
            st.markdown(f'<div class="note">📋 <b>시정조치</b> — {grade["action"]}</div>',
                        unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("예상 불량률", f"{dp['ppm']:,.0f} ppm")
            m2.metric("예상 수율", f"{dp['yield']:.3f} %")
            m3.metric("시그마 수준", f"{dp['sigma_level']:.2f} σ")
            st.caption("ppm·수율은 Cpk·정규근사 기반 추정치, 시그마수준은 1.5σ shift 가정.")
            st.markdown(f"**추천 관리도** → `{rec_type}`  ·  {rec_reason}")
            if not norm_res["normal"]:
                st.warning(f"⚠️ 정규성 미충족(p={norm_res['p']:.4f}). '정규성' 탭에서 Box-Cox 변환을 권장합니다.")
        with c2:
            st.plotly_chart(gauge(res["Cpk"], "Cpk"), width='stretch', key="ov_gauge")

        st.markdown("##### 공정 분포 한눈에 보기")
        st.plotly_chart(plot_capability(values, res, target), width='stretch', key="ov_cap")

    # ── 공정능력 상세 ──
    with tabs[1]:
        st.markdown("#### 공정능력지수 상세 계산")
        st.plotly_chart(plot_capability(values, res, target), width='stretch', key="cap_detail")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**단기(잠재) 공정능력 — 군내변동만 고려**")
            st.latex(r"C_p=\frac{USL-LSL}{6\sigma_{within}}\qquad "
                     r"C_{pk}=\min\!\left(\frac{USL-\mu}{3\sigma_{within}},\frac{\mu-LSL}{3\sigma_{within}}\right)")
            st.dataframe(pd.DataFrame({
                "항목": ["Cp", "Cpk", "σ_within", "합동표준편차 s_p"],
                "값": [f"{res['Cp']:.4f}", f"{res['Cpk']:.4f}",
                       f"{res['sigma_within']:.4f}",
                       f"{res['s_p']:.4f}" if res['s_p'] else "—"]}),
                hide_index=True, width='stretch')
        with c2:
            st.markdown("**장기 공정능력 — 군내+군간변동 고려**")
            st.latex(r"P_p=\frac{USL-LSL}{6\sigma_{overall}}\qquad "
                     r"\sigma_{overall}=\frac{s}{c_4(n)}")
            st.dataframe(pd.DataFrame({
                "항목": ["Pp", "Ppk", "σ_overall", "전체평균 μ"],
                "값": [f"{res['Pp']:.4f}", f"{res['Ppk']:.4f}",
                       f"{res['sigma_overall']:.4f}", f"{res['x_bar']:.4f}"]}),
                hide_index=True, width='stretch')
        st.markdown(f"표본수 n={res['n']}, 부분군수 k={res['k']}, 규격 [{LSL}, {USL}]")

    # ── 정규성 ──
    with tabs[2]:
        st.markdown("#### Shapiro-Wilk 정규성 검정")
        c1, c2 = st.columns([1, 1])
        with c1:
            if norm_res["normal"]:
                st.markdown(f'<div class="okbox">✅ p-value = {norm_res["p"]:.4f} ≥ 0.05 → '
                            f'정규성 만족. 공정능력지수 산출이 유효합니다.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="rulehit">❌ p-value = {norm_res["p"]:.4f} < 0.05 → '
                            f'정규성 미충족. Box-Cox 변환 후 재계산을 권장합니다.</div>', unsafe_allow_html=True)
            st.metric("검정통계량 W", f"{norm_res['stat']:.4f}")
        with c2:
            st.plotly_chart(plot_qq(values), width='stretch', key="qq")

        if not norm_res["normal"]:
            st.markdown("---")
            st.markdown("#### 🔧 Box-Cox 변환 (정규성 회복)")
            if np.all(values > 0):
                xt, lam, shift = sc.boxcox_transform(values)
                nt2 = sc.normality_test(xt)
                fig = make_subplots(rows=1, cols=2,
                                    subplot_titles=["원본 (비대칭)", f"Box-Cox 변환 (λ={lam:.3f})"])
                fig.add_trace(go.Histogram(x=values, nbinsx=20, marker_color="#F87171",
                                           opacity=.75, showlegend=False), 1, 1)
                fig.add_trace(go.Histogram(x=xt, nbinsx=20, marker_color="#0EA5A4",
                                           opacity=.75, showlegend=False), 1, 2)
                fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10),
                                  plot_bgcolor="#fff", paper_bgcolor="#fff")
                st.plotly_chart(fig, width='stretch', key="boxcox")
                if nt2["normal"]:
                    st.markdown(f'<div class="okbox">✅ 변환 후 p-value = {nt2["p"]:.4f} → 정규성 회복! '
                                f'(λ≈{lam:.3f}, λ≈0 로그·λ≈0.5 제곱근·λ≈1 변환없음)</div>',
                                unsafe_allow_html=True)
                else:
                    st.info(f"변환 후 p-value = {nt2['p']:.4f}. 추가 변환이 필요할 수 있습니다.")
            else:
                st.warning("Box-Cox는 양수 데이터에만 적용됩니다. (음수/0 포함 시 Yeo-Johnson 권장)")

    # ── 관리도 ──
    with tabs[3]:
        st.markdown("#### 계량형 관리도")
        st.markdown(f'<div class="note">🤖 <b>자동 추천</b>: 부분군 크기 {sub_size} → '
                    f'<b>{rec_type}</b> · {rec_reason}</div>', unsafe_allow_html=True)
        opt = ["Xbar-R", "Xbar-S", "I-MR"]
        default = opt.index(rec_type) if rec_type in opt else 0
        ct = st.radio("관리도 선택", opt, index=default, horizontal=True, key="v_ct")
        win = st.slider("I-MR 윈도우 크기 w", 2, 5, 3) if ct == "I-MR" else 3
        charts = sc.variable_control_chart(df, sg_col, var_col, ct, win)
        st.plotly_chart(plot_control_chart(charts, f"{ct} Control Chart of {var_col}"),
                        width='stretch', key="vcc")
        st.caption("🔴 X 표시 = 관리한계(UCL/LCL) 이탈점. 강의록 Shewhart 관리도 CL/UCL/LCL 공식 적용.")

    # ── Nelson ──
    with tabs[4]:
        st.markdown("#### 🚨 Nelson's Rules 자동 이상탐지")
        st.caption("강의록의 Nelson's Rule 8종을 코드로 구현하여 관리한계 이탈뿐 아니라 추세·진동·편향 패턴까지 자동 검출합니다.")
        opt = ["Xbar-R", "Xbar-S", "I-MR"]
        ct2 = st.radio("대상 관리도", opt,
                       index=opt.index(rec_type) if rec_type in opt else 0,
                       horizontal=True, key="nelson_ct")
        charts = sc.variable_control_chart(df, sg_col, var_col, ct2, 3)
        primary = list(charts.keys())[0]
        pchart = charts[primary]
        sigma = sc.estimate_sigma_from_chart(pchart)
        viol = sc.nelson_rules(pchart["point"].values, pchart["CL"].iloc[0], sigma)
        nelson_map = {primary: viol}
        st.plotly_chart(plot_control_chart({primary: pchart},
                        f"{primary} chart · Nelson 위반 강조", nelson_map),
                        width='stretch', key="nelson_chart")
        if viol:
            st.markdown(f"##### 검출된 위반 규칙 {len(viol)}종")
            for rule, idxs in sorted(viol.items()):
                pos = [str(pchart.index[i]) for i in idxs]
                st.markdown(f'<div class="rulehit">🟠 {sc.NELSON_DESC[rule]} '
                            f'→ 부분군 {", ".join(pos)}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="okbox">✅ Nelson 8종 규칙 위반 없음 — 공정이 안정적인 관리상태입니다.</div>',
                        unsafe_allow_html=True)

    # ── 관리도 재작성 ──
    with tabs[5]:
        st.markdown("#### 🔄 관리도 재작성 (이상 부분군 반복 제거)")
        st.caption("관리한계 이탈 부분군을 제거 → 관리한계 재계산 → 모든 점이 관리상태가 될 때까지 반복(강의록 재작성 절차 자동화).")
        opt = ["Xbar-R", "Xbar-S"]
        ct3 = st.radio("대상 관리도", opt,
                       index=opt.index(rec_type) if rec_type in opt else 0,
                       horizontal=True, key="recreate_ct")
        hist = sc.recreate_control_chart(df, sg_col, var_col, ct3)
        st.markdown(f"**총 {len(hist)}회 반복** 후 안정화")
        prog = pd.DataFrame([{
            "반복": h["iter"], "부분군 수": h["n_groups"],
            "이탈 부분군": ", ".join(map(str, h["ooc"])) if h["ooc"] else "없음(안정)"
        } for h in hist])
        st.dataframe(prog, hide_index=True, width='stretch')
        sel = st.select_slider("반복 단계 보기", options=[h["iter"] for h in hist],
                               value=hist[-1]["iter"])
        hsel = next(h for h in hist if h["iter"] == sel)
        st.plotly_chart(plot_control_chart(
            hsel["charts"], f"{ct3} · {sel}회차 (부분군 {hsel['n_groups']}개)"),
            width='stretch', key="recreate_chart")
        first, last = hist[0]["charts"][list(hist[0]["charts"].keys())[0]], \
            hist[-1]["charts"][list(hist[-1]["charts"].keys())[0]]
        c1, c2 = st.columns(2)
        c1.metric("초기 UCL", f"{first['UCL'].iloc[0]:.3f}")
        c2.metric("최종 UCL", f"{last['UCL'].iloc[0]:.3f}",
                  delta=f"{last['UCL'].iloc[0]-first['UCL'].iloc[0]:.3f} (한계 폭 축소)")

    # ── What-if ──
    with tabs[6]:
        st.markdown("#### 🧪 What-if 시뮬레이터")
        st.caption("공정 평균이 치우치거나 산포가 커지면 Cp/Cpk가 어떻게 변하는지 실시간으로 확인합니다.")
        base_mean, base_std = float(np.mean(values)), float(res["sigma_within"])
        c1, c2 = st.columns(2)
        shift = c1.slider("평균 이동 (μ shift)", -3.0, 3.0, 0.0, 0.1,
                          help="규격 단위로 평균을 이동")
        scale = c2.slider("산포 배율 (σ ×)", 0.3, 3.0, 1.0, 0.1)
        new_mean = base_mean + shift
        new_std = base_std * scale
        cp_new = (USL - LSL) / (6 * new_std)
        cpk_new = min((USL - new_mean) / (3 * new_std), (new_mean - LSL) / (3 * new_std))
        g = sc.capability_grade(cpk_new)
        dp = sc.dpmo_from_capability(cpk_new, new_mean, new_std, LSL, USL)
        k1, k2, k3, k4 = st.columns(4)
        with k1: kpi_card("Cp", f"{cp_new:.3f}", f"기존 {res['Cp']:.3f}", "#0EA5A4")
        with k2: kpi_card("Cpk", f"{cpk_new:.3f}", f"기존 {res['Cpk']:.3f}", g["color"])
        with k3: kpi_card("예상 불량률", f"{dp['ppm']:,.0f}", "ppm", g["color"])
        with k4: kpi_card("판정", f"등급 {g['grade']}", g["level"], g["color"])
        xs = np.linspace(LSL - 2 * new_std, USL + 2 * new_std, 400)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=norm.pdf(xs, base_mean, base_std), mode="lines",
                                 line=dict(color="#94A3B8", width=2, dash="dot"), name="기존 공정"))
        fig.add_trace(go.Scatter(x=xs, y=norm.pdf(xs, new_mean, new_std), mode="lines",
                                 line=dict(color="#0EA5A4", width=3), fill="tozeroy",
                                 fillcolor="rgba(14,165,164,.15)", name="시뮬레이션"))
        fig.add_vline(x=LSL, line=dict(color=C_LCL, dash="dash"), annotation_text="LSL")
        fig.add_vline(x=USL, line=dict(color=C_UCL, dash="dash"), annotation_text="USL")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10),
                          plot_bgcolor="#fff", paper_bgcolor="#fff",
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width='stretch', key="whatif")


# ──────────────────────────────────────────────────────────────────────────
#  계수형 분석
# ──────────────────────────────────────────────────────────────────────────
else:
    is_defects = attr_kind.startswith("결점")
    var_kind = "defects" if is_defects else "defectives"
    rec_type, rec_reason = sc.recommend_chart("attribute", attr_type=var_kind)
    equal_size = df[size_col].nunique() == 1
    if is_defects:
        opt = ["C", "U"]; default = "C" if equal_size else "U"
    else:
        opt = ["NP", "P"]; default = "NP" if equal_size else "P"

    tabs = st.tabs(["📊 개요", "🎛️ 관리도(SPC)", "🚨 Nelson 이상탐지", "📋 데이터"])

    with tabs[0]:
        st.markdown(f'<div class="note">🤖 <b>자동 추천</b>: {rec_reason} · '
                    f'표본 크기 {"동일" if equal_size else "가변"} → <b>{default}</b> 관리도</div>',
                    unsafe_allow_html=True)
        charts = sc.count_control_chart(df, sg_col, size_col, var_col, default)
        ch = list(charts.values())[0]
        ooc = ((ch["point"] > ch["UCL"]) | (ch["point"] < ch["LCL"])).sum()
        c = st.columns(4)
        with c[0]: kpi_card("부분군 수", f"{len(ch)}", "Lot", "#0EA5A4")
        with c[1]: kpi_card("중심선 CL", f"{ch['CL'].iloc[0]:.4f}", default, "#6366F1")
        with c[2]: kpi_card("총 관측", f"{int(df[var_col].sum())}", "건", "#0EA5A4")
        with c[3]: kpi_card("관리이탈", f"{int(ooc)}", "점", "#DC2626" if ooc else "#16A34A")
        st.plotly_chart(plot_control_chart(charts, f"{default} Control Chart of {var_col}"),
                        width='stretch', key="cnt_ov")

    with tabs[1]:
        st.markdown("#### 계수형 관리도")
        ct = st.radio("관리도 선택", opt, index=opt.index(default), horizontal=True, key="c_ct")
        charts = sc.count_control_chart(df, sg_col, size_col, var_col, ct)
        st.plotly_chart(plot_control_chart(charts, f"{ct} Control Chart of {var_col}"),
                        width='stretch', key="cnt_chart")
        st.caption("불량(NP·P)은 이항분포, 결점(C·U)은 포아송분포 기반. 강의록 계수형 관리도 공식 적용.")

    with tabs[2]:
        st.markdown("#### 🚨 Nelson's Rules 자동 이상탐지")
        charts = sc.count_control_chart(df, sg_col, size_col, var_col, default)
        ch = list(charts.values())[0]
        sigma = sc.estimate_sigma_from_chart(ch)
        viol = sc.nelson_rules(ch["point"].values, ch["CL"].iloc[0], sigma)
        st.plotly_chart(plot_control_chart({default: ch},
                        f"{default} chart · Nelson 위반 강조", {default: viol}),
                        width='stretch', key="cnt_nelson")
        if viol:
            for rule, idxs in sorted(viol.items()):
                pos = [str(ch.index[i]) for i in idxs]
                st.markdown(f'<div class="rulehit">🟠 {sc.NELSON_DESC[rule]} → {", ".join(pos)}</div>',
                            unsafe_allow_html=True)
        else:
            st.markdown('<div class="okbox">✅ Nelson 8종 규칙 위반 없음 — 안정적 관리상태입니다.</div>',
                        unsafe_allow_html=True)

    with tabs[3]:
        st.dataframe(df, width='stretch', height=420)

# 데이터 다운로드 & 미리보기 (공통)
with st.expander("📥 현재 데이터 미리보기 / 다운로드"):
    st.dataframe(df.head(50), width='stretch')
    buf = io.StringIO(); df.to_csv(buf, index=False)
    st.download_button("CSV 다운로드", buf.getvalue(), "spc_data.csv", "text/csv")
