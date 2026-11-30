
import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="따릉이 대여량과 강수량 분석",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 비가 따릉이 대여 건수에 영향을 미칠까?")
st.markdown(
    "서울의 날짜별 따릉이 대여 건수와 기상청 시간별 강수량 자료를 결합해 "
    "날짜에 따른 대여량 변화와 강수량·대여량의 관계를 회귀분석으로 살펴봅니다."
)

BIKE_FILENAME = "서울특별시 공공자전거 일별 대여건수_26.1-6.csv"
RAIN_FILENAME = "OBS_ASOS_TIM_20261127133619.csv"


def find_data_file(exact_name, patterns):
    if os.path.exists(exact_name):
        return exact_name

    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return None


@st.cache_data
def load_data():
    bike_path = find_data_file(
        BIKE_FILENAME,
        ["*공공자전거*일별*대여건수*.csv", "*대여건수*.csv"]
    )
    rain_path = find_data_file(
        RAIN_FILENAME,
        ["OBS_ASOS_TIM_*.csv", "*시간*강수량*.csv"]
    )

    if bike_path is None:
        raise FileNotFoundError(
            f"따릉이 파일을 찾을 수 없습니다: {BIKE_FILENAME}"
        )

    if rain_path is None:
        raise FileNotFoundError(
            f"시간별 강수량 파일을 찾을 수 없습니다: {RAIN_FILENAME}"
        )

    bike = pd.read_csv(bike_path, encoding="cp949")

    required_bike = ["대여일자", "대여건수"]
    missing_bike = [
        c for c in required_bike if c not in bike.columns
    ]

    if missing_bike:
        raise ValueError(
            "따릉이 파일에 필요한 열이 없습니다: "
            + ", ".join(missing_bike)
        )

    bike = bike[required_bike].copy()
    bike["날짜"] = pd.to_datetime(
        bike["대여일자"], errors="coerce"
    )
    bike["대여건수"] = pd.to_numeric(
        bike["대여건수"], errors="coerce"
    )

    bike = bike.dropna(subset=["날짜", "대여건수"])
    bike["날짜"] = bike["날짜"].dt.normalize()

    bike = (
        bike.groupby("날짜", as_index=False)["대여건수"]
        .sum()
        .sort_values("날짜")
        .reset_index(drop=True)
    )

    rain = pd.read_csv(rain_path, encoding="cp949")

    required_rain = ["일시", "강수량(mm)"]
    missing_rain = [
        c for c in required_rain if c not in rain.columns
    ]

    if missing_rain:
        raise ValueError(
            "기상청 파일에 필요한 열이 없습니다: "
            + ", ".join(missing_rain)
        )

    rain = rain[required_rain].copy()
    rain["관측시각"] = pd.to_datetime(
        rain["일시"], errors="coerce"
    )
    rain["강수량(mm)"] = pd.to_numeric(
        rain["강수량(mm)"], errors="coerce"
    )

    rain = rain.dropna(subset=["관측시각"])
    rain["날짜"] = rain["관측시각"].dt.normalize()

    rain_daily = (
        rain.groupby("날짜")
        .agg(
            **{
                "강수량(mm)": (
                    "강수량(mm)",
                    lambda s: s.sum(min_count=1)
                ),
                "유효 시간 관측 수": (
                    "강수량(mm)", "count"
                ),
                "시간 자료 행 수": (
                    "강수량(mm)", "size"
                )
            }
        )
        .reset_index()
    )

    merged = bike.merge(
        rain_daily, on="날짜", how="left"
    )

    merged = (
        merged.sort_values("날짜")
        .reset_index(drop=True)
    )

    return bike, rain_daily, merged, bike_path, rain_path


try:
    bike, rain_daily, merged, bike_path, rain_path = load_data()

except Exception as e:
    st.error(f"데이터를 불러오는 중 문제가 발생했습니다.\n\n{e}")
    st.info(
        "main.py와 두 CSV 파일을 같은 프로젝트 폴더에 넣고 "
        "파일 이름을 확인해 주세요."
    )
    st.stop()


# 날짜별 회귀분석
bike = bike.copy()

bike["경과일"] = (
    bike["날짜"] - bike["날짜"].min()
).dt.days

x_date = bike["경과일"].to_numpy(dtype=float)
y_date = bike["대여건수"].to_numpy(dtype=float)

if len(bike) < 2:
    st.error("회귀분석을 하려면 유효한 날짜 데이터가 2일 이상 필요합니다.")
    st.stop()

date_slope, date_intercept = np.polyfit(
    x_date, y_date, 1
)

date_pred = date_slope * x_date + date_intercept

date_r = float(np.corrcoef(x_date, y_date)[0, 1])
date_r2 = date_r ** 2


# 강수량 회귀분석
rain_valid = merged.dropna(
    subset=["강수량(mm)", "대여건수"]
).copy()

rain_valid = rain_valid[
    np.isfinite(rain_valid["강수량(mm)"])
].copy()

if len(rain_valid) < 2:
    st.error("강수량과 대여 건수가 함께 있는 날짜가 부족합니다.")
    st.stop()

x_rain = rain_valid["강수량(mm)"].to_numpy(dtype=float)
y_rain = rain_valid["대여건수"].to_numpy(dtype=float)

rain_slope, rain_intercept = np.polyfit(
    x_rain, y_rain, 1
)

rain_r = float(np.corrcoef(x_rain, y_rain)[0, 1])
rain_r2 = rain_r ** 2


# 전체 데이터 안내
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
    "강수량 회귀분석은 두 자료가 같은 날짜에 존재하고 "
    "강수량 값이 있는 날짜만 사용합니다."
)

st.divider()


# ------------------------------------------------
# 그래프 1. 날짜별 대여 건수
# ------------------------------------------------

st.header("1. 날짜별 따릉이 대여 건수 변화")

st.markdown(
    "**무엇을 보여 주나요?** "
    "2026년 1월부터 6월까지 날짜별 따릉이 대여 건수의 변화입니다. "
    "파란 선은 실제 대여 건수이고, 붉은 점선은 전체 기간의 회귀선입니다."
)

fig_date = go.Figure()

fig_date.add_trace(
    go.Scatter(
        x=bike["날짜"],
        y=bike["대여건수"],
        mode="lines+markers",
        name="실제 대여 건수",
        line=dict(width=2),
        marker=dict(size=4),
        customdata=bike["날짜"].dt.strftime(
            "%Y년 %m월 %d일"
        ),
        hovertemplate=(
            "날짜: %{customdata}<br>"
            "대여 건수: %{y:,.0f}건<extra></extra>"
        )
    )
)

fig_date.add_trace(
    go.Scatter(
        x=bike["날짜"],
        y=date_pred,
        mode="lines",
        name="선형 회귀선",
        line=dict(
            color="#E45756",
            width=3,
            dash="dash"
        ),
        hovertemplate=(
            "회귀선 예측: %{y:,.0f}건<extra></extra>"
        )
    )
)

fig_date.update_layout(
    title="날짜별 따릉이 대여 건수와 전체 기간 추세",
    xaxis_title="날짜",
    yaxis_title="따릉이 대여 건수(건)",
    height=570,
    hovermode="x unified",
    legend=dict(
        orientation="h",
        y=1.12,
        x=0
    ),
    margin=dict(
        l=20,
        r=25,
        t=85,
        b=75
    ),
    xaxis=dict(
        tickformat="%-m월 %-d일",
        dtick=7 * 24 * 60 * 60 * 1000,
        tickangle=-45,
        showgrid=True
    ),
    yaxis=dict(
        tickformat=",d",
        rangemode="tozero",
        gridcolor="#E8EDF3"
    )
)

st.plotly_chart(
    fig_date,
    use_container_width=True
)

st.markdown("**날짜에 따른 회귀분석 결과**")

d1, d2, d3, d4 = st.columns(4)

d1.metric("기울기", f"{date_slope:,.2f}건/일")
d2.metric("절편", f"{date_intercept:,.2f}")
d3.metric("상관계수", f"{date_r:.3f}")
d4.metric("결정계수 R²", f"{date_r2:.3f}")

st.info(
    f"회귀식: 대여 건수 예측값 = "
    f"{date_slope:,.2f} × 경과일 + {date_intercept:,.2f}\n\n"
    f"분석 기간이 하루 지날 때마다 회귀선의 예측 대여 건수는 "
    f"평균적으로 약 {date_slope:,.0f}건 증가하는 추세입니다. "
    f"결정계수 R²={date_r2:.3f}은 이 선형 추세가 날짜별 "
    f"대여 건수 변동의 약 {date_r2 * 100:.1f}%를 설명한다는 뜻입니다. "
    "이는 날짜에 따른 추세이며, 기온이나 계절 등 다른 원인을 "
    "구분해 설명하는 결과는 아닙니다."
)

st.divider()


# ------------------------------------------------
# 그래프 2. 강수량과 대여 건수
# ------------------------------------------------

st.header("2. 강수량과 따릉이 대여 건수의 관계")

st.markdown(
    "**무엇을 보여 주나요?** "
    "가로축은 하루 동안 관측된 시간별 강수량의 합계(mm), "
    "세로축은 같은 날짜의 따릉이 대여 건수입니다. "
    "점 하나가 하루를 뜻하며, 회귀선은 두 값 사이의 "
    "전체적인 선형 관계를 나타냅니다."
)

line_x = np.linspace(
    float(x_rain.min()),
    float(x_rain.max()),
    100
)

line_y = rain_slope * line_x + rain_intercept

fig_rain = go.Figure()

fig_rain.add_trace(
    go.Scatter(
        x=x_rain,
        y=y_rain,
        mode="markers",
        name="실제 관측값",
        marker=dict(
            size=9,
            opacity=0.78
        ),
        customdata=rain_valid["날짜"].dt.strftime(
            "%Y년 %m월 %d일"
        ),
        hovertemplate=(
            "날짜: %{customdata}<br>"
            "하루 강수량 합계: %{x:.1f}mm<br>"
            "따릉이 대여 건수: %{y:,.0f}건"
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

st.markdown("**강수량과 대여 건수의 회귀분석 결과**")

r1, r2, r3, r4 = st.columns(4)

r1.metric("회귀계수(기울기)", f"{rain_slope:,.2f}")
r2.metric("절편", f"{rain_intercept:,.2f}")
r3.metric("상관계수", f"{rain_r:.3f}")
r4.metric("결정계수 R²", f"{rain_r2:.3f}")

st.info(
    f"회귀식: 대여 건수 예측값 = "
    f"{rain_slope:,.2f} × 강수량(mm) + {rain_intercept:,.2f}\n\n"
    f"상관계수는 {rain_r:.3f}으로 약한 음의 상관관계를 보입니다. "
    f"회귀선 기준으로는 강수량이 1mm 증가할 때 예측 대여 건수가 "
    f"약 {abs(rain_slope):,.0f}건 감소하는 관계입니다. "
    f"결정계수 R²={rain_r2:.3f}이므로 강수량 하나로 설명되는 "
    f"대여 건수 변동은 약 {rain_r2 * 100:.1f}%입니다. "
    "따라서 강수량만으로 따릉이 대여 건수를 충분히 설명할 수 없습니다."
)

# ------------------------------------------------
# 해석할 때 주의할 점
# ------------------------------------------------

st.divider()

st.header("3. 그래프를 해석할 때 주의할 점")

st.markdown(
    "- **상관관계와 인과관계는 다릅니다.** 회귀분석에서 음의 관계가 나타났다고 해서 비만이 대여량 감소의 원인이라고 확정할 수는 없습니다.\n"
    "- **강수량 자료의 관측 공백이 있습니다.** 시간별 강수량이 비어 있는 날짜는 강수량 0mm로 간주하지 않고 분석에서 제외했습니다.\n"
    "- **일부 날짜는 하루 전체의 시간별 관측이 충분하지 않을 수 있습니다.** 따라서 시간별 자료가 일부만 있는 날짜의 하루 강수량 합계는 실제 일강수량과 차이가 날 수 있습니다.\n"
    "- **다른 영향 요인도 있습니다.** 기온, 요일, 주말·공휴일, 계절, 미세먼지 등도 대여 건수에 영향을 줄 수 있지만 이번 단순 회귀분석에는 포함하지 않았습니다.\n"
    "- **이상치는 임의로 삭제하지 않았습니다.** 실제 관측값일 수 있으므로 그래프에 유지했으며, 결과를 해석할 때 극단적인 값의 영향을 고려해야 합니다."
)

with st.expander("분석에 사용된 데이터 파일"):
    st.write(f"따릉이 데이터: `{os.path.basename(bike_path)}`")
    st.write(f"강수량 데이터: `{os.path.basename(rain_path)}`")
    st.write(f"따릉이 자료 행 수: {len(bike):,}일")
    st.write(f"강수량 자료의 날짜 수: {len(rain_daily):,}일")
    st.write(f"강수량 회귀분석에 사용한 날짜 수: {len(rain_valid):,}일")

st.caption(
    "분석 방법: 최소제곱법을 이용한 단순 선형회귀. "
    "날짜별 추세 분석과 강수량-대여량 관계 분석은 서로 다른 회귀모형입니다."
)
