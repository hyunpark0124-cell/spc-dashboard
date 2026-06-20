# 🏭 스마트 공정 모니터링 대시보드

**공정능력분석(Process Capability) + 통계적공정관리(SPC) 웹 애플리케이션**
홍익대학교 스마트제조 강의록(08 공정능력분석 / 09 통계적공정관리) 기반.

데이터를 바꾸면 모든 분석(공정능력지수·관리도·이상탐지)이 **실시간으로 재계산**됩니다.

---

## ✨ 주요 기능

### 기본 기능 (강의록 충실 구현)
- **공정능력지수** Cp · Cpk · Pp · Ppk — 강의록 수식 그대로 (군내/전체 변동, 합동표준편차, 불편화 상수 c4·d2·d3·d4)
- **계량형 관리도** Xbar-R · Xbar-S · I-MR — CL/UCL/LCL 공식 + A2·A3·D3·D4·B3·B4 불편화 계수표 내장
- **계수형 관리도** P · NP(이항분포) · C · U(포아송분포)
- **정규성 검정** Shapiro-Wilk + Q-Q Plot
- CSV 업로드 / 샘플 데이터 생성 → 자동 재분석

### 🎯 차별화 기능
1. **Nelson's Rules 8종 자동 이상탐지** — 관리한계 이탈뿐 아니라 추세·진동·편향 패턴까지 코드로 검출 (강의록의 Nelson's Rule을 직접 구현)
2. **관리도 자동 재작성** — 이상 부분군을 반복 제거하며 관리한계가 안정될 때까지 자동 재계산 (강의록 재작성 절차 자동화)
3. **관리도 자동 추천** — 데이터 유형·부분군 크기로 적합 관리도를 의사결정나무에 따라 추천
4. **Box-Cox 자동 변환** — 정규성 미충족 시 변환 전후 비교 + 정규성 회복 확인
5. **DPMO / 수율 / 시그마 수준 추정** — 공정능력지수로부터 예상 불량률(ppm) 산출
6. **What-if 시뮬레이터** — 평균 이동·산포 배율을 슬라이더로 조절하며 Cp/Cpk 실시간 변화 확인
7. **커스텀 UI** — 그라데이션 헤더, KPI 카드, 게이지, 공정능력 판정 배지/시정조치

---

## 🚀 배포 방법 (택 1)

### 방법 A — Streamlit Community Cloud (추천, 무료)

1. **GitHub 레포 생성**: github.com 로그인 → New repository → 이 폴더의 모든 파일(`app.py`, `spc_core.py`, `requirements.txt`, `.streamlit/`, `sample_data/`)을 업로드 → public 으로 생성
2. **배포**: [share.streamlit.io](https://share.streamlit.io) 접속 → GitHub 계정으로 로그인
3. 우측 상단 **"Create app"** → **"Yup, I have an app"**
4. Repository / Branch / **Main file path = `app.py`** 입력
5. (선택) App URL 에서 원하는 주소 지정 → **Deploy** 클릭
6. 몇 분 후 `https://<원하는이름>.streamlit.app` 주소가 생성됩니다. 이 링크를 제출하세요.

> 코드를 GitHub에 수정 push 하면 앱이 자동으로 갱신됩니다.

### 방법 B — Hugging Face Spaces (git 없이 드래그앤드롭, 백업용)

1. [huggingface.co](https://huggingface.co) 가입 → 우측 상단 **New → Space**
2. SDK = **Streamlit** 선택, 이름 입력 후 Create
3. **Files → Add file → Upload files** 로 모든 파일을 드래그앤드롭
4. 자동 빌드 후 `https://huggingface.co/spaces/<계정>/<이름>` 주소 생성

---

## 💻 로컬 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📁 폴더 구조
```
spc_app/
├── app.py                  # Streamlit 메인 앱 (UI, 7개 분석 탭)
├── spc_core.py             # 분석 엔진 (강의록 수식 1:1 구현)
├── requirements.txt        # 의존성
├── .streamlit/config.toml  # 테마
└── sample_data/            # 예제 CSV
    ├── sample_capability_PVC.csv          # 강의록 PVC 예제 (정답 재현용)
    ├── sample_capability_thickness.csv    # 계량형 (이상점 포함)
    ├── sample_attribute_defectives.csv    # 계수형 불량 (NP/P)
    └── sample_attribute_defects.csv       # 계수형 결점 (C/U)
```

## ✅ 검증
`sample_capability_PVC.csv` 업로드 시 강의록 PVC 예제 정답을 그대로 재현합니다:
**Cp=1.3047, Cpk=1.2130, Pp=1.0958, Ppk=1.0188** (σ_within=127.7392, σ_overall=152.0920)
