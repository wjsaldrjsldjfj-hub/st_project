
import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------
# 페이지 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="따릉이 대여량과 강수량 분석",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 비가 따릉이 대여 건수에 영향을 미칠까?")
st.markdown(
    "서울의 날짜별 따릉이 대여 건수와 기상청 강수량 자료를 결합해 "
    "날짜에 따른 대여량 변화와 비가 온 날의 대여량 변화를 비교합니다."
)

# ---------------------------------------------------------
# 데이터 파일 찾기
# ---------------------------------------------------------
BIKE_FILENAME = "서울특별시 공공자전거 일별 대여건수_26.1-6.csv"
RAIN_FILENAME = "OBS_ASOS_TIM_20261127133619.csv"


def find_data_file(exact_name, patterns, required_columns):
    search_roots = [
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__))
    ]

    candidates = []

    if os.path.exists(exact_name):
        candidates.append(exact_name)

    for root in search_roots:
        for pattern in patterns:
            candidates.extend(
                glob.glob(
                    os.path.join(root, pattern),
                    recursive=True
                )
            )

        candidates.extend(
            glob.glob(
                os.path.join(root, "**", "*.csv"),
                recursive=True
            )
        )

    candidates = list(dict.fromkeys(candidates))

    # 파일 이름에 관련 단어가 있는 파일을 우선 탐색
    candidates.sort(
        key=lambda p: (
            0 if any(word in os.path.basename(p) for word in ["공공자전거", "OBS_ASOS"]) else 1
        )
    )

    for path in candidates:
        if not os.path.isfile(path):
            continue

        for encoding in ["cp949", "utf-8-sig", "utf-8"]:
            try:
                header = pd.read_csv(
                    path,
                    encoding=encoding,
                    nrows=0
                ).columns.tolist()

                if all(col in header for col in required_columns):
                    return path

            except Exception:
                continue

    return None


def read_csv_auto(path):
    for encoding in ["cp949", "utf-8-sig", "utf-8"]:
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception:
            continue

    raise ValueError(f"CSV 파일을 읽을 수 없습니다: {path}")


@st.cache_data
def load_data():

    bike_path = find_data_file(
        BIKE_FILENAME,
        ["*공공자전거*대여건수*.csv", "*대여건수*.csv"],
        ["대여일자", "대여건수"]
    )

    rain_path = find_data_file(
        RAIN_FILENAME,
        ["OBS_ASOS_TIM_*.csv", "*강수량*.csv"],
        ["일시", "강수량(mm)"]
    )

    if bike_path is None:
        raise FileNotFoundError(
            "따릉이 CSV를 찾지 못했습니다. "
            "대여일자와 대여건수 열이 있는 CSV를 프로젝트에 넣어 주세요."
        )

    if rain_path is None:
        raise FileNotFoundError(
            "시간별 강수량 CSV를 찾지 못했습니다. "
            "일시와 강수량(mm) 열이 있는 CSV를 프로젝트에 넣어 주세요."
        )

    # -----------------------------------------------------
    # 따릉이 자료
    # -----------------------------------------------------
    bike_raw = read_csv_auto(bike_path)

    bike = bike_raw[["대여일자", "대여건수"]].copy()

    bike["날짜"] = pd.to_datetime(
        bike["대여일자"],
        errors="coerce"
    )

    bike["대여건수"] = pd.to_numeric(
        bike["대여건수"],
        errors="coerce"
    )

    bike = bike.dropna(
        subset=["날짜", "대여건수"]
    )

    bike["날짜"] = bike["날짜"].dt.normalize()

    bike = (
        bike.groupby("날짜", as_index=False)["대여건수"]
        .sum()
        .sort_values("날짜")
        .reset_index(drop=True)
    )

    # -----------------------------------------------------
    # 기상청 시간별 강수량 자료
    # -----------------------------------------------------
    rain_raw = read_csv_auto(rain_path)

    rain = rain_raw[["일시", "강수량(mm)"]].copy()

    rain["관측시각"] = pd.to_datetime(
        rain["일시"],
        errors="coerce"
    )

    rain["강수량(mm)"] = pd.to_numeric(
        rain["강수량(mm)"],
        errors="coerce"
    )

    rain = rain.dropna(
        subset=["관측시각"]
    )

    rain["날짜"] = rain["관측시각"].dt.normalize()

    # 하루 강수량 합계 계산
    # 관측값이 모두 결측인 날짜는 0mm로 바꾸지 않음
    rain_sum = (
        rain.groupby("날짜")["강수량(mm)"]
        .sum(min_count=1)
    )

    rain_count = (
        rain.groupby("날짜")["강수량(mm)"]
        .count()
    )

    rain_daily = pd.concat(
        [rain_sum, rain_count],
        axis=1
    ).reset_index()

    rain_daily.columns = [
        "날짜",
        "강수량(mm)",
        "유효 시간 관측 수"
    ]

    # -----------------------------------------------------
    # 두 자료 결합
    # -----------------------------------------------------
    merged = pd.merge(
        bike,
        rain_daily,
        on="날짜",
        how="left"
    )

    merged = merged.sort_values(
        "날짜"
    ).reset_index(drop=True)

    return bike, rain_daily, merged, bike_path, rain_path


try:
    bike, rain_daily, merged, bike_path, rain_path = load_data()

except Exception as e:
    st.error(
        f"데이터를 불러오는 중 문제가 발생했습니다.\n\n{e}"
    )

    st.info(
        "main.py와 두 CSV 파일을 같은 프로젝트 폴더에 넣고 "
        "파일 이름과 열 이름을 확인해 주세요."
    )

    st.stop()


# ---------------------------------------------------------
# 날짜별 회귀분석
# ---------------------------------------------------------
bike = bike.copy()

bike["경과일"] = (
    bike["날짜"] - bike["날짜"].min()
).dt.days

x_date = bike["경과일"].to_numpy(dtype=float)
y_date = bike["대여건수"].to_numpy(dtype=float)

if len(bike) < 2:
    st.error("날짜별 회귀분석을 하려면 데이터가 2일 이상 필요합니다.")
    st.stop()

date_slope, date_intercept = np.polyfit(
    x_date,
    y_date,
    1
)

date_pred = (
    date_slope * x_date + date_intercept
)

date_r = float(
    np.corrcoef(x_date, y_date)[0, 1]
)

date_r2 = date_r ** 2


# ---------------------------------------------------------
# 강수량 회귀분석
# ---------------------------------------------------------
rain_valid = merged.dropna(
    subset=["강수량(mm)", "대여건수"]
).copy()

rain_valid = rain_valid[
    np.isfinite(rain_valid["강수량(mm)"])
]

if len(rain_valid) < 2:
    st.error(
        "강수량과 대여 건수가 함께 있는 날짜가 2일 미만입니다."
    )
    st.stop()

x_rain = rain_valid["강수량(mm)"].to_numpy(dtype=float)
y_rain = rain_valid["대여건수"].to_numpy(dtype=float)

rain_slope, rain_intercept = np.polyfit(
    x_rain,
    y_rain,
    1
)

rain_r = float(
    np.corrcoef(x_rain, y_rain)[0, 1]
)

rain_r2 = rain_r ** 2


# ---------------------------------------------------------
# 자료 요약
# ---------------------------------------------------------
start_date = bike["날짜"].min()
end_date = bike["날짜"].max()

missing_rain_days = int(
    merged["강수량(mm)"].isna().sum()
)

st.subheader("분석 자료 한눈에 보기")

info1, info2, info3, info4 = st.columns(4)

info1.metric(
    "따릉이 자료 기간",
    f"{start_date:%Y.%m.%d} ~ {end_date:%Y.%m.%d}"
)

info2.metric(
    "따릉이 날짜 수",
    f"{len(bike):,}일"
)

info3.metric(
    "강수량과 결합된 날짜",
    f"{len(rain_valid):,}일"
)

info4.metric(
    "강수량 결측 날짜",
    f"{missing_rain_days:,}일"
)

st.caption(
    "자료 출처: 서울시 공공자전거 일별 대여 건수, "
    "기상청 서울(108) 시간별 강수량. "
    "강수량이 확인되지 않는 날짜는 0mm로 처리하지 않았습니다."
)

st.divider()


# =========================================================
# 그래프 1. 날짜별 대여 건수 + 회귀선 + 강수량
# =========================================================
st.header("1. 날짜별 따릉이 대여 건수와 강수량 변화")

st.markdown(
    """
    **이 그래프는 날짜별 따릉이 대여 건수와 강수량을 함께 비교합니다.**

    - 파란색 선: 실제 따릉이 대여 건수
    - 빨간색 점선: 날짜에 따른 대여 건수 선형 회귀선
    - 초록색 막대: 하루 강수량 합계
    - 왼쪽 세로축: 따릉이 대여 건수(건)
    - 오른쪽 세로축: 하루 강수량(mm)

    강수량 막대가 높은 날짜에 대여 건수가 어떻게 변하는지 비교해 보세요.
    """
)

# 두 개의 세로축을 사용하는 그래프
fig_date = make_subplots(
    specs=[[{"secondary_y": True}]]
)

# 강수량 막대
rain_plot = merged.dropna(
    subset=["강수량(mm)"]
).copy()

fig_date.add_trace(
    go.Bar(
        x=rain_plot["날짜"],
        y=rain_plot["강수량(mm)"],
        name="하루 강수량",
        marker=dict(
            color="rgba(46, 160, 90, 0.45)"
        ),
        opacity=0.8,
        customdata=rain_plot["날짜"].dt.strftime(
            "%Y년 %m월 %d일"
        ),
        hovertemplate=(
            "날짜: %{customdata}"
            "<br>하루 강수량: %{y:.1f}mm"
            "<extra></extra>"
        )
    ),
    secondary_y=True
)

# 실제 따릉이 대여 건수
fig_date.add_trace(
    go.Scatter(
        x=bike["날짜"],
        y=bike["대여건수"],
        mode="lines+markers",
        name="실제 대여 건수",
        line=dict(
            color="#2878D0",
            width=2
        ),
        marker=dict(size=4),
        customdata=bike["날짜"].dt.strftime(
            "%Y년 %m월 %d일"
        ),
        hovertemplate=(
            "날짜: %{customdata}"
            "<br>따릉이 대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    ),
    secondary_y=False
)

# 날짜별 회귀선
fig_date.add_trace(
    go.Scatter(
        x=bike["날짜"],
        y=date_pred,
        mode="lines",
        name="대여 건수 회귀선",
        line=dict(
            color="#E45756",
            width=3,
            dash="dash"
        ),
        hovertemplate=(
            "회귀선 예측 대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    ),
    secondary_y=False
)

fig_date.update_layout(
    title="날짜별 따릉이 대여 건수와 강수량 비교",
    height=650,
    hovermode="x unified",
    barmode="overlay",
    legend=dict(
        orientation="h",
        y=1.12,
        x=0
    ),
    margin=dict(
        l=20,
        r=30,
        t=90,
        b=80
    ),
    xaxis=dict(
        title="날짜",
        tickformat="%-m월 %-d일",
        dtick=7 * 24 * 60 * 60 * 1000,
        tickangle=-45,
        showgrid=True
    )
)

fig_date.update_yaxes(
    title_text="따릉이 대여 건수(건)",
    tickformat=",d",
    rangemode="tozero",
    gridcolor="#E8EDF3",
    secondary_y=False
)

fig_date.update_yaxes(
    title_text="하루 강수량(mm)",
    rangemode="tozero",
    showgrid=False,
    secondary_y=True
)

st.plotly_chart(
    fig_date,
    use_container_width=True
)

st.caption(
    "그래프를 읽을 때 왼쪽 축은 대여 건수, 오른쪽 축은 강수량이라는 점에 주의하세요. "
    "두 축의 숫자 크기는 서로 다른 단위입니다."
)


# ---------------------------------------------------------
# 날짜별 회귀분석 결과
# ---------------------------------------------------------
st.markdown("**날짜에 따른 대여 건수 회귀분석 결과**")

d1, d2, d3, d4 = st.columns(4)

d1.metric(
    "기울기",
    f"{date_slope:,.2f}건/일"
)

d2.metric(
    "절편",
    f"{date_intercept:,.2f}"
)

d3.metric(
    "상관계수",
    f"{date_r:.3f}"
)

d4.metric(
    "결정계수 R²",
    f"{date_r2:.3f}"
)

if date_slope > 0:
    date_trend = (
        f"하루가 지날 때마다 회귀선의 예측 대여 건수가 "
        f"약 {abs(date_slope):,.0f}건 증가하는 추세입니다."
    )
elif date_slope < 0:
    date_trend = (
        f"하루가 지날 때마다 회귀선의 예측 대여 건수가 "
        f"약 {abs(date_slope):,.0f}건 감소하는 추세입니다."
    )
else:
    date_trend = "날짜에 따른 뚜렷한 선형 증가 또는 감소 추세가 없습니다."

st.info(
    f"회귀식: 대여 건수 예측값 = "
    f"{date_slope:,.2f} × 경과일 + {date_intercept:,.2f}\n\n"
    f"{date_trend} "
    f"결정계수 R²={date_r2:.3f}은 날짜에 따른 선형 추세가 "
    f"대여 건수 변동의 약 {date_r2 * 100:.1f}%를 설명한다는 뜻입니다. "
    "이 결과만으로 기온이나 계절 등 다른 원인을 구분할 수는 없습니다."
)

st.divider()


# =========================================================
# 그래프 2. 강수량과 대여 건수 산점도 + 회귀선
# =========================================================
st.header("2. 강수량과 따릉이 대여 건수의 관계")

st.markdown(
    """
    **이 그래프는 하루 강수량과 같은 날짜의 따릉이 대여 건수 사이의 관계를 보여 줍니다.**

    - 점 하나는 하루의 관측값입니다.
    - 가로축은 하루 강수량 합계(mm)입니다.
    - 세로축은 따릉이 대여 건수(건)입니다.
    - 빨간색 선은 선형 회귀선입니다.
    """
)

line_x = np.linspace(
    float(x_rain.min()),
    float(x_rain.max()),
    100
)

line_y = (
    rain_slope * line_x + rain_intercept
)

fig_rain = go.Figure()

fig_rain.add_trace(
    go.Scatter(
        x=x_rain,
        y=y_rain,
        mode="markers",
        name="실제 관측값",
        marker=dict(
            size=9,
            opacity=0.78,
            color="#2878D0"
        ),
        customdata=rain_valid["날짜"].dt.strftime(
            "%Y년 %m월 %d일"
        ),
        hovertemplate=(
            "날짜: %{customdata}"
            "<br>하루 강수량: %{x:.1f}mm"
            "<br>따릉이 대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    )
)

fig_rain.add_trace(
    go.Scatter(
        x=line_x,
        y=line_y,
        mode="lines",
        name="선형 회귀선",
        line=dict(
            color="#E45756",
            width=3
        ),
        hovertemplate=(
            "회귀선 예측 대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    )
)

fig_rain.update_layout(
    title="하루 강수량과 따릉이 대여 건수의 관계",
    xaxis_title="하루 강수량 합계(mm)",
    yaxis_title="따릉이 대여 건수(건)",
    height=570,
    hovermode="closest",
    legend=dict(
        orientation="h",
        y=1.12,
        x=0
    ),
    margin=dict(
        l=20,
        r=25,
        t=85,
        b=65
    ),
    xaxis=dict(
        rangemode="tozero",
        gridcolor="#E8EDF3"
    ),
    yaxis=dict(
        tickformat=",d",
        rangemode="tozero",
        gridcolor="#E8EDF3"
    )
)

st.plotly_chart(
    fig_rain,
    use_container_width=True
)


# ---------------------------------------------------------
# 강수량 회귀분석 결과
# ---------------------------------------------------------
st.markdown("**강수량과 대여 건수의 회귀분석 결과**")

r1, r2, r3, r4 = st.columns(4)

r1.metric(
    "회귀계수(기울기)",
    f"{rain_slope:,.2f}"
)

r2.metric(
    "절편",
    f"{rain_intercept:,.2f}"
)

r3.metric(
    "상관계수",
    f"{rain_r:.3f}"
)

r4.metric(
    "결정계수 R²",
    f"{rain_r2:.3f}"
)

if rain_slope < 0:
    rain_trend = (
        f"강수량이 1mm 증가할 때 회귀선의 예측 대여 건수는 "
        f"약 {abs(rain_slope):,.0f}건 감소하는 관계입니다."
    )
elif rain_slope > 0:
    rain_trend = (
        f"강수량이 1mm 증가할 때 회귀선의 예측 대여 건수는 "
        f"약 {abs(rain_slope):,.0f}건 증가하는 관계입니다."
    )
else:
    rain_trend = "강수량과 대여 건수 사이에 선형적인 변화가 거의 없습니다."

st.info(
    f"회귀식: 대여 건수 예측값 = "
    f"{rain_slope:,.2f} × 강수량(mm) + {rain_intercept:,.2f}\n\n"
    f"상관계수는 {rain_r:.3f}입니다. {rain_trend} "
    f"결정계수 R²={rain_r2:.3f}이므로 강수량 하나로 설명되는 "
    f"대여 건수 변동은 약 {rain_r2 * 100:.1f}%입니다. "
    "따라서 강수량만으로 따릉이 대여 건수를 충분히 설명할 수 없습니다."
)


# =========================================================
# 그래프 해석 시 주의할 점
# =========================================================
st.divider()

st.header("3. 그래프를 해석할 때 주의할 점")

st.markdown(
    """
    - **상관관계와 인과관계는 다릅니다.** 회귀분석에서 음의 관계가 나타났다고 해서 비만이 대여량 감소의 원인이라고 확정할 수는 없습니다.
    - **강수량이 없는 날짜는 0mm로 처리하지 않았습니다.** 관측값이 확인되지 않는 날짜는 결측으로 남겼습니다.
    - **시간별 관측 공백이 있을 수 있습니다.** 하루 중 일부 시간의 강수량 자료가 누락되었다면 실제 하루 강수량 합계와 차이가 날 수 있습니다.
    - **다른 영향 요인도 있습니다.** 기온, 요일, 주말·공휴일, 계절 등도 대여 건수에 영향을 줄 수 있지만 이번 단순 회귀분석에는 포함하지 않았습니다.
    - **이상치는 임의로 삭제하지 않았습니다.** 실제 관측값일 수 있으므로 그래프에 유지했습니다.
    """
)

with st.expander("분석에 사용된 데이터 파일"):
    st.write(
        f"따릉이 데이터: `{os.path.basename(bike_path)}`"
    )

    st.write(
        f"강수량 데이터: `{os.path.basename(rain_path)}`"
    )

    st.write(
        f"따릉이 자료 날짜 수: {len(bike):,}일"
    )

    st.write(
        f"강수량 자료 날짜 수: {len(rain_daily):,}일"
    )

    st.write(
        f"강수량 회귀분석에 사용한 날짜 수: {len(rain_valid):,}일"
    )

st.caption(
    "분석 방법: 최소제곱법을 이용한 단순 선형회귀. "
    "날짜별 추세 분석과 강수량-대여량 관계 분석은 서로 다른 회귀모형입니다."
)
