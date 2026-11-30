import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ==========================================
# 기본 설정
# ==========================================

st.set_page_config(
    page_title="따릉이와 강수량 분석",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 비가 따릉이 대여 건수에 영향을 미칠까?")

st.markdown("""
서울시 따릉이 대여 자료와 기상청 강수량 자료를 이용하여
날짜별 대여 건수의 변화와 강수량에 따른 대여 건수의 관계를 분석합니다.
""")


# ==========================================
# 데이터 파일 자동 찾기
# ==========================================

def read_csv_auto(path, nrows=None):
    for encoding in ["cp949", "utf-8-sig", "utf-8"]:
        try:
            return pd.read_csv(path, encoding=encoding, nrows=nrows)
        except Exception:
            pass
    raise ValueError(f"CSV 파일을 읽을 수 없습니다: {path}")


def find_csv(required_columns):
    roots = [
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__))
    ]

    files = []

    for root in roots:
        files.extend(
            glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
        )

    files = list(dict.fromkeys(files))

    for path in files:
        try:
            header = read_csv_auto(path, nrows=0)
            columns = [str(c).strip() for c in header.columns]

            if all(c in columns for c in required_columns):
                return path

        except Exception:
            continue

    return None


# ==========================================
# 데이터 불러오기
# ==========================================

@st.cache_data
def load_data():

    bike_path = find_csv(["대여일자", "대여건수"])
    rain_path = find_csv(["일시", "강수량(mm)"])

    if bike_path is None:
        raise FileNotFoundError(
            "따릉이 CSV를 찾지 못했습니다. "
            "대여일자와 대여건수 열이 있는 파일을 확인해 주세요."
        )

    if rain_path is None:
        raise FileNotFoundError(
            "강수량 CSV를 찾지 못했습니다. "
            "일시와 강수량(mm) 열이 있는 파일을 확인해 주세요."
        )

    # 따릉이 데이터
    bike = read_csv_auto(bike_path)

    bike = bike[["대여일자", "대여건수"]].copy()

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

    # 기상청 시간별 강수량 데이터
    rain = read_csv_auto(rain_path)

    rain = rain[["일시", "강수량(mm)"]].copy()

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

    # 날짜별 강수량 합계
    rain_sum = (
        rain.groupby("날짜")["강수량(mm)"]
        .sum(min_count=1)
    )

    rain_count = (
        rain.groupby("날짜")["강수량(mm)"]
        .count()
    )

    rain_rows = (
        rain.groupby("날짜")["강수량(mm)"]
        .size()
    )

    rain_daily = pd.concat(
        [rain_sum, rain_count, rain_rows],
        axis=1
    ).reset_index()

    rain_daily.columns = [
        "날짜",
        "강수량(mm)",
        "유효 시간 관측 수",
        "시간 자료 행 수"
    ]

    # 두 데이터 결합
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
    st.error(f"데이터를 불러오는 중 문제가 발생했습니다.\n\n{e}")
    st.stop()


# ==========================================
# 날짜별 회귀분석
# ==========================================

bike["경과일"] = (
    bike["날짜"] - bike["날짜"].min()
).dt.days

x_date = bike["경과일"].to_numpy(dtype=float)
y_date = bike["대여건수"].to_numpy(dtype=float)

if len(bike) < 2:
    st.error("날짜별 데이터가 2개 이상 필요합니다.")
    st.stop()

date_slope, date_intercept = np.polyfit(
    x_date,
    y_date,
    1
)

date_pred = (
    date_slope * x_date + date_intercept
)

date_r = np.corrcoef(
    x_date,
    y_date
)[0, 1]

date_r2 = date_r ** 2


# ==========================================
# 강수량 회귀분석
# ==========================================

rain_valid = merged.dropna(
    subset=["강수량(mm)", "대여건수"]
).copy()

rain_valid = rain_valid[
    np.isfinite(rain_valid["강수량(mm)"])
]

if len(rain_valid) < 2:
    st.error("강수량과 대여 건수가 함께 있는 날짜가 부족합니다.")
    st.stop()

x_rain = rain_valid["강수량(mm)"].to_numpy(dtype=float)
y_rain = rain_valid["대여건수"].to_numpy(dtype=float)

rain_slope, rain_intercept = np.polyfit(
    x_rain,
    y_rain,
    1
)

rain_r = np.corrcoef(
    x_rain,
    y_rain
)[0, 1]

rain_r2 = rain_r ** 2


# ==========================================
# 데이터 요약
# ==========================================

st.divider()
st.header("📊 분석 자료 요약")

start_date = bike["날짜"].min()
end_date = bike["날짜"].max()

missing_days = merged["강수량(mm)"].isna().sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "분석 시작일",
    start_date.strftime("%Y년 %m월 %d일")
)

c2.metric(
    "분석 종료일",
    end_date.strftime("%Y년 %m월 %d일")
)

c3.metric(
    "따릉이 관측 날짜",
    f"{len(bike):,}일"
)

c4.metric(
    "강수량 결측 날짜",
    f"{missing_days:,}일"
)

st.caption(
    "따릉이 자료와 기상청 자료를 날짜 기준으로 결합했습니다. "
    "강수량이 없는 날짜는 0mm로 임의 변경하지 않았습니다."
)


# ==========================================
# 그래프 1. 날짜별 대여 건수
# ==========================================

st.divider()
st.header("1. 날짜별 따릉이 대여 건수 변화")

st.markdown("""
이 그래프는 날짜에 따라 따릉이 대여 건수가 어떻게 변했는지 보여줍니다.

- 파란색 선: 실제 따릉이 대여 건수
- 빨간색 점선: 날짜에 따른 선형 회귀선
- 가로축: 날짜
- 세로축: 하루 대여 건수
""")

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
            "대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    )
)

fig_date.add_trace(
    go.Scatter(
        x=bike["날짜"],
        y=date_pred,
        mode="lines",
        name="회귀선",
        line=dict(
            color="red",
            width=3,
            dash="dash"
        )
    )
)

fig_date.update_layout(
    title="날짜별 따릉이 대여 건수와 회귀선",
    xaxis_title="날짜",
    yaxis_title="대여 건수(건)",
    height=600,
    hovermode="x unified",
    xaxis=dict(
        tickformat="%-m월 %-d일",
        dtick=7 * 24 * 60 * 60 * 1000,
        tickangle=-45
    ),
    yaxis=dict(
        tickformat=",d",
        rangemode="tozero"
    ),
    legend=dict(
        orientation="h",
        y=1.12
    )
)

st.plotly_chart(
    fig_date,
    use_container_width=True
)

st.subheader("날짜별 회귀분석 결과")

a, b, c, d = st.columns(4)

a.metric("기울기", f"{date_slope:,.2f}")
b.metric("절편", f"{date_intercept:,.2f}")
c.metric("상관계수", f"{date_r:.3f}")
d.metric("결정계수 R²", f"{date_r2:.3f}")

st.info(
    f"회귀식: 대여 건수 = {date_slope:,.2f} × 경과일 "
    f"+ {date_intercept:,.2f}\n\n"
    f"결정계수는 {date_r2:.3f}이며, 날짜에 따른 선형 추세가 "
    f"대여 건수 변화의 약 {date_r2 * 100:.1f}%를 설명합니다."
)


# ==========================================
# 그래프 2. 강수량과 대여 건수
# ==========================================

st.divider()
st.header("2. 강수량과 따릉이 대여 건수의 관계")

st.markdown("""
이 그래프는 비가 내린 양과 따릉이 대여 건수 사이의 관계를 보여줍니다.

- 점 하나는 하루의 관측값입니다.
- 가로축은 하루 강수량 합계(mm)입니다.
- 세로축은 하루 따릉이 대여 건수입니다.
- 빨간색 선은 두 변수의 선형 회귀선입니다.
""")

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
            opacity=0.75
        ),
        customdata=rain_valid["날짜"].dt.strftime(
            "%Y년 %m월 %d일"
        ),
        hovertemplate=(
            "날짜: %{customdata}<br>"
            "강수량: %{x:.1f}mm<br>"
            "대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    )
)

fig_rain.add_trace(
    go.Scatter(
        x=line_x,
        y=line_y,
        mode="lines",
        name="회귀선",
        line=dict(
            color="red",
            width=3
        )
    )
)

fig_rain.update_layout(
    title="하루 강수량과 따릉이 대여 건수의 관계",
    xaxis_title="하루 강수량 합계(mm)",
    yaxis_title="따릉이 대여 건수(건)",
    height=600,
    hovermode="closest",
    xaxis=dict(
        rangemode="tozero"
    ),
    yaxis=dict(
        tickformat=",d",
        rangemode="tozero"
    ),
    legend=dict(
        orientation="h",
        y=1.12
    )
)

st.plotly_chart(
    fig_rain,
    use_container_width=True
)

st.subheader("강수량 회귀분석 결과")

a, b, c, d = st.columns(4)

a.metric(
    "기울기",
    f"{rain_slope:,.2f}"
)

b.metric(
    "절편",
    f"{rain_intercept:,.2f}"
)

c.metric(
    "상관계수",
    f"{rain_r:.3f}"
)

d.metric(
    "결정계수 R²",
    f"{rain_r2:.3f}"
)

st.info(
    f"회귀식: 대여 건수 = {rain_slope:,.2f} × 강수량 "
    f"+ {rain_intercept:,.2f}\n\n"
    f"상관계수는 {rain_r:.3f}으로 "
    f"{'음의' if rain_r < 0 else '양의'} 상관관계를 보입니다.\n\n"
    f"결정계수 R²은 {rain_r2:.3f}으로, "
    f"강수량이 대여 건수 변동의 약 {rain_r2 * 100:.1f}%를 설명합니다."
)


# ==========================================
# 결과 해석 및 한계
# ==========================================

st.divider()
st.header("3. 분석 결과 이해하기")

st.markdown("""
### 그래프에서 알 수 있는 점

1. 날짜별 그래프를 통해 날짜에 따른 따릉이 대여 건수의 변화 추세를 확인할 수 있습니다.
2. 강수량 산점도를 통해 비가 많이 오는 날과 적게 오는 날의 대여 건수를 비교할 수 있습니다.
3. 회귀선의 기울기가 음수라면 강수량이 많아질수록 대여 건수가 감소하는 경향을 뜻합니다.

### 분석의 한계

- 회귀분석은 상관관계를 보여 주며 인과관계를 증명하지는 않습니다.
- 기온, 요일, 주말, 공휴일 등 다른 요인은 이번 분석에 포함하지 않았습니다.
- 시간별 강수량 관측이 빠진 날짜는 분석에서 제외됩니다.
- 이상치는 실제 관측값일 가능성이 있어 임의로 삭제하지 않았습니다.
""")

with st.expander("사용한 데이터 파일 확인"):
    st.write("따릉이 파일:", os.path.basename(bike_path))
    st.write("강수량 파일:", os.path.basename(rain_path))
    st.write("따릉이 날짜 수:", len(bike))
    st.write("강수량 자료 날짜 수:", len(rain_daily))
    st.write("회귀분석에 사용한 날짜 수:", len(rain_valid))

st.caption(
    "분석 방법: 최소제곱법을 이용한 단순 선형회귀분석"
)
