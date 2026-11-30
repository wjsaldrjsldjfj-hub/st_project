
import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# =========================================================
# 1. 기본 설정
# =========================================================
st.set_page_config(
    page_title="따릉이 대여량과 강수량 분석",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 비가 따릉이 대여 건수에 영향을 미칠까?")

st.markdown(
    """
    서울의 따릉이 일별 대여 건수와 기상청 강수량 자료를 결합하여
    날짜별 대여량 변화와 강수량에 따른 대여 건수의 관계를 분석합니다.
    """
)


# =========================================================
# 2. CSV 파일 읽기 및 자동 탐색
# =========================================================
def read_csv_auto(path, nrows=None):
    last_error = None

    for encoding in ["cp949", "utf-8-sig", "utf-8"]:
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                nrows=nrows
            )
        except Exception as e:
            last_error = e

    raise ValueError(
        f"CSV 파일을 읽을 수 없습니다: {path}\n{last_error}"
    )


def get_csv_candidates():
    roots = list(dict.fromkeys([
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__))
    ]))

    candidates = []

    for root in roots:
        candidates.extend(
            glob.glob(
                os.path.join(root, "**", "*.csv"),
                recursive=True
            )
        )

    return list(dict.fromkeys(candidates))


def find_bike_file():
    candidates = get_csv_candidates()

    candidates.sort(
        key=lambda path: (
            0 if "공공자전거" in os.path.basename(path) else 1,
            0 if "대여건수" in os.path.basename(path) else 1
        )
    )

    for path in candidates:
        try:
            columns = read_csv_auto(
                path,
                nrows=0
            ).columns.astype(str).tolist()

            if (
                "대여일자" in columns
                and "대여건수" in columns
            ):
                return path

        except Exception:
            continue

    return None


def find_rain_file(exclude_path=None):
    candidates = get_csv_candidates()

    candidates.sort(
        key=lambda path: (
            0 if "OBS_ASOS" in os.path.basename(path) else 1,
            0 if "강수량" in os.path.basename(path) else 1
        )
    )

    for path in candidates:

        if exclude_path:
            if os.path.abspath(path) == os.path.abspath(exclude_path):
                continue

        try:
            columns = read_csv_auto(
                path,
                nrows=0
            ).columns.astype(str).tolist()

            date_exists = any(
                col in columns
                for col in ["일시", "날짜", "일자"]
            )

            rain_exists = any(
                col in columns
                for col in [
                    "강수량(mm)",
                    "일강수량(mm)",
                    "일강수량"
                ]
            )

            if date_exists and rain_exists:
                return path

        except Exception:
            continue

    return None


# =========================================================
# 3. 데이터 불러오기
# =========================================================
@st.cache_data
def load_data():

    bike_path = find_bike_file()

    if bike_path is None:
        raise FileNotFoundError(
            "따릉이 CSV 파일을 찾지 못했습니다.\n"
            "'대여일자', '대여건수' 열이 있는 파일을 "
            "프로젝트 폴더에 넣어 주세요."
        )

    rain_path = find_rain_file(
        exclude_path=bike_path
    )

    if rain_path is None:
        raise FileNotFoundError(
            "강수량 CSV 파일을 찾지 못했습니다.\n"
            "날짜 열과 '강수량(mm)' 또는 '일강수량(mm)' 열이 "
            "있는 파일을 프로젝트 폴더에 넣어 주세요."
        )

    # -----------------------------------------------------
    # 따릉이 데이터
    # -----------------------------------------------------
    bike_raw = read_csv_auto(bike_path)

    bike = bike_raw[
        ["대여일자", "대여건수"]
    ].copy()

    bike["날짜"] = pd.to_datetime(
        bike["대여일자"],
        errors="coerce"
    )

    bike["대여건수"] = pd.to_numeric(
        bike["대여건수"],
        errors="coerce"
    )

    # 날짜 또는 대여 건수가 없는 행 제거
    bike = bike.dropna(
        subset=["날짜", "대여건수"]
    )

    bike["날짜"] = bike["날짜"].dt.normalize()

    # 날짜별 대여 건수 합계
    bike = (
        bike.groupby("날짜", as_index=False)["대여건수"]
        .sum()
        .sort_values("날짜")
        .reset_index(drop=True)
    )

    # -----------------------------------------------------
    # 강수량 데이터
    # -----------------------------------------------------
    rain_raw = read_csv_auto(rain_path)

    date_col = next(
        (
            col for col in ["일시", "날짜", "일자"]
            if col in rain_raw.columns
        ),
        None
    )

    rain_col = next(
        (
            col for col in [
                "강수량(mm)",
                "일강수량(mm)",
                "일강수량"
            ]
            if col in rain_raw.columns
        ),
        None
    )

    if date_col is None or rain_col is None:
        raise ValueError(
            "강수량 자료에서 날짜 또는 강수량 열을 찾지 못했습니다."
        )

    rain = rain_raw[
        [date_col, rain_col]
    ].copy()

    rain["날짜"] = pd.to_datetime(
        rain[date_col],
        errors="coerce"
    )

    rain[rain_col] = pd.to_numeric(
        rain[rain_col],
        errors="coerce"
    )

    rain = rain.dropna(
        subset=["날짜"]
    )

    rain["날짜"] = rain["날짜"].dt.normalize()

    # 시간별 자료라면 하루 강수량 합계
    if rain_col == "강수량(mm)":

        rain_daily = (
            rain.groupby("날짜")[rain_col]
            .sum(min_count=1)
            .rename("강수량(mm)")
            .reset_index()
        )

        rain_type = "시간별 강수량 자료"

    # 일별 자료라면 해당 날짜의 일강수량 사용
    else:

        rain_daily = (
            rain.groupby("날짜")[rain_col]
            .mean()
            .rename("강수량(mm)")
            .reset_index()
        )

        rain_type = "일별 강수량 자료"

    # -----------------------------------------------------
    # 두 데이터 결합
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

    return (
        bike,
        rain_daily,
        merged,
        bike_path,
        rain_path,
        rain_type
    )


try:
    (
        bike,
        rain_daily,
        merged,
        bike_path,
        rain_path,
        rain_type
    ) = load_data()

except Exception as e:
    st.error(
        f"데이터를 불러오는 중 오류가 발생했습니다.\n\n{e}"
    )

    st.info(
        "main.py와 따릉이 CSV, 기상청 강수량 CSV를 "
        "프로젝트 폴더에 넣어 주세요."
    )

    st.stop()


# =========================================================
# 4. 날짜별 회귀분석
# =========================================================
bike = bike.copy()

bike["경과일"] = (
    bike["날짜"] - bike["날짜"].min()
).dt.days

x_date = bike["경과일"].to_numpy(dtype=float)
y_date = bike["대여건수"].to_numpy(dtype=float)

if len(bike) < 2:
    st.error(
        "회귀분석을 하려면 따릉이 자료가 2일 이상 필요합니다."
    )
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

date_r = (
    float(date_r)
    if np.isfinite(date_r)
    else 0.0
)

date_r2 = date_r ** 2


# =========================================================
# 5. 강수량 회귀분석
# =========================================================
rain_valid = merged.dropna(
    subset=["강수량(mm)", "대여건수"]
).copy()

rain_valid = rain_valid[
    np.isfinite(rain_valid["강수량(mm)"])
]

if (
    len(rain_valid) >= 2
    and rain_valid["강수량(mm)"].nunique() >= 2
):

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

    rain_r = (
        float(rain_r)
        if np.isfinite(rain_r)
        else 0.0
    )

    rain_r2 = rain_r ** 2

else:

    x_rain = np.array([])
    y_rain = np.array([])

    rain_slope = np.nan
    rain_intercept = np.nan
    rain_r = np.nan
    rain_r2 = np.nan


# =========================================================
# 6. 이상치 판별: IQR 방식
# =========================================================
q1 = bike["대여건수"].quantile(0.25)
q3 = bike["대여건수"].quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

bike["이상치"] = (
    (bike["대여건수"] < lower_bound)
    | (bike["대여건수"] > upper_bound)
)

outliers = bike[
    bike["이상치"]
].copy()


# =========================================================
# 7. 상위 5일과 하위 5일 계산
# =========================================================
top5 = (
    bike.nlargest(
        min(5, len(bike)),
        "대여건수"
    )
    .sort_values(
        "대여건수",
        ascending=False
    )
    .reset_index(drop=True)
)

top5["순위표시"] = [
    f"{i + 1}등"
    for i in range(len(top5))
]

bottom5 = (
    bike.nsmallest(
        min(5, len(bike)),
        "대여건수"
    )
    .sort_values(
        "대여건수",
        ascending=True
    )
    .reset_index(drop=True)
)

bottom5["순위표시"] = [
    f"하위 {i + 1}등"
    for i in range(len(bottom5))
]


# =========================================================
# 8. 자료 요약
# =========================================================
st.subheader("📊 분석 자료 한눈에 보기")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "분석 기간",
    f"{bike['날짜'].min():%Y.%m.%d} ~ {bike['날짜'].max():%Y.%m.%d}"
)

c2.metric(
    "따릉이 날짜 수",
    f"{len(bike):,}일"
)

c3.metric(
    "강수량 결합 날짜",
    f"{len(rain_valid):,}일"
)

c4.metric(
    "IQR 기준 이상치",
    f"{len(outliers):,}일"
)

st.caption(
    f"따릉이 파일: {os.path.basename(bike_path)} | "
    f"강수량 파일: {os.path.basename(rain_path)} | "
    f"자료 유형: {rain_type}"
)

st.divider()


# =========================================================
# 9. 그래프 1: 날짜별 대여 건수 + 강수량
# =========================================================
st.header("1. 날짜별 따릉이 대여 건수와 강수량")

st.markdown(
    """
    **그래프 표시 방법**

    - 파란색 선: 실제 따릉이 대여 건수
    - 빨간색 점선: 대여 건수 회귀선
    - 초록색 막대: 하루 강수량
    - 주황색 마름모: IQR 기준 이상치
    - 노란색 별: 대여 건수 상위 1등~5등
    - 보라색 역삼각형: 대여 건수 하위 1등~5등
    """
)

fig = make_subplots(
    specs=[[{"secondary_y": True}]]
)

# ---------------------------------------------------------
# 강수량 막대
# ---------------------------------------------------------
rain_plot = merged.dropna(
    subset=["강수량(mm)"]
).copy()

fig.add_trace(
    go.Bar(
        x=rain_plot["날짜"],
        y=rain_plot["강수량(mm)"],
        name="하루 강수량",
        marker_color="rgba(46, 160, 90, 0.38)",
        hovertemplate=(
            "날짜: %{x|%Y년 %m월 %d일}"
            "<br>강수량: %{y:.1f}mm"
            "<extra></extra>"
        )
    ),
    secondary_y=True
)

# ---------------------------------------------------------
# 실제 대여 건수
# ---------------------------------------------------------
fig.add_trace(
    go.Scatter(
        x=bike["날짜"],
        y=bike["대여건수"],
        mode="lines+markers",
        name="실제 대여 건수",
        line=dict(
            color="#2878D0",
            width=2
        ),
        marker=dict(
            size=5
        ),
        hovertemplate=(
            "날짜: %{x|%Y년 %m월 %d일}"
            "<br>대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    ),
    secondary_y=False
)

# ---------------------------------------------------------
# 날짜별 회귀선
# ---------------------------------------------------------
fig.add_trace(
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
            "회귀선 예측값: %{y:,.0f}건"
            "<extra></extra>"
        )
    ),
    secondary_y=False
)

# ---------------------------------------------------------
# 이상치 표시
# ---------------------------------------------------------
if not outliers.empty:

    fig.add_trace(
        go.Scatter(
            x=outliers["날짜"],
            y=outliers["대여건수"],
            mode="markers+text",
            name="IQR 이상치",
            text=["이상치"] * len(outliers),
            textposition="top center",
            textfont=dict(
                color="#D66A00",
                size=11
            ),
            marker=dict(
                symbol="diamond",
                size=14,
                color="#F28E2B",
                line=dict(
                    width=1,
                    color="black"
                )
            ),
            hovertemplate=(
                "<b>이상치</b>"
                "<br>날짜: %{x|%Y년 %m월 %d일}"
                "<br>대여 건수: %{y:,.0f}건"
                "<extra></extra>"
            )
        ),
        secondary_y=False
    )

# ---------------------------------------------------------
# 상위 5일 표시: 1등~5등
# ---------------------------------------------------------
fig.add_trace(
    go.Scatter(
        x=top5["날짜"],
        y=top5["대여건수"],
        mode="markers+text",
        name="대여 건수 상위 5일",
        text=top5["순위표시"],
        textposition="top center",
        textfont=dict(
            color="#9A7200",
            size=13
        ),
        marker=dict(
            symbol="star",
            size=18,
            color="#FFD21F",
            line=dict(
                width=1,
                color="#8A6D00"
            )
        ),
        hovertemplate=(
            "<b>%{text}</b>"
            "<br>날짜: %{x|%Y년 %m월 %d일}"
            "<br>대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    ),
    secondary_y=False
)

# ---------------------------------------------------------
# 하위 5일 표시: 하위 1등~5등
# ---------------------------------------------------------
fig.add_trace(
    go.Scatter(
        x=bottom5["날짜"],
        y=bottom5["대여건수"],
        mode="markers+text",
        name="대여 건수 하위 5일",
        text=bottom5["순위표시"],
        textposition="bottom center",
        textfont=dict(
            color="#8245AD",
            size=12
        ),
        marker=dict(
            symbol="triangle-down",
            size=15,
            color="#A66DD4",
            line=dict(
                width=1,
                color="#542078"
            )
        ),
        hovertemplate=(
            "<b>%{text}</b>"
            "<br>날짜: %{x|%Y년 %m월 %d일}"
            "<br>대여 건수: %{y:,.0f}건"
            "<extra></extra>"
        )
    ),
    secondary_y=False
)

# ---------------------------------------------------------
# 그래프 레이아웃
# ---------------------------------------------------------
fig.update_layout(
    title="날짜별 따릉이 대여 건수·강수량 및 순위",
    height=720,
    hovermode="x unified",
    barmode="overlay",
    legend=dict(
        orientation="h",
        y=1.16,
        x=0
    ),
    margin=dict(
        l=20,
        r=30,
        t=110,
        b=80
    ),
    xaxis=dict(
        title="날짜",
        tickformat="%m월 %d일",
        dtick=7 * 24 * 60 * 60 * 1000,
        tickangle=-45
    )
)

fig.update_yaxes(
    title_text="따릉이 대여 건수(건)",
    tickformat=",d",
    rangemode="tozero",
    secondary_y=False
)

fig.update_yaxes(
    title_text="하루 강수량(mm)",
    rangemode="tozero",
    showgrid=False,
    secondary_y=True
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "왼쪽 세로축은 대여 건수(건), 오른쪽 세로축은 강수량(mm)입니다. "
    "서로 단위가 다르므로 축을 구분해서 읽어야 합니다."
)


# =========================================================
# 10. 날짜별 회귀분석 결과
# =========================================================
st.subheader("📈 날짜별 대여 건수 회귀분석")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "기울기",
    f"{date_slope:,.2f}건/일"
)

m2.metric(
    "절편",
    f"{date_intercept:,.2f}"
)

m3.metric(
    "상관계수",
    f"{date_r:.3f}"
)

m4.metric(
    "결정계수 R²",
    f"{date_r2:.3f}"
)

if date_slope > 0:
    date_direction = "증가"
elif date_slope < 0:
    date_direction = "감소"
else:
    date_direction = "거의 일정"

st.info(
    f"회귀식: 예측 대여 건수 = "
    f"{date_slope:,.2f} × 경과일 + {date_intercept:,.2f}\n\n"
    f"날짜가 하루 지날 때마다 회귀선의 예측 대여 건수는 "
    f"약 {abs(date_slope):,.0f}건 {date_direction}하는 추세입니다.\n\n"
    f"결정계수 R²={date_r2:.3f}입니다."
)


# =========================================================
# 11. 상위 5일과 하위 5일 표
# =========================================================
st.divider()

st.header("2. 대여 건수 상위 5일과 하위 5일")

left, right = st.columns(2)

with left:

    st.markdown("**🏆 대여 건수 상위 5일**")

    top_table = top5[
        ["순위표시", "날짜", "대여건수"]
    ].copy()

    top_table["날짜"] = (
        top_table["날짜"].dt.strftime("%Y-%m-%d")
    )

    top_table = top_table.rename(
        columns={
            "순위표시": "순위",
            "대여건수": "대여 건수(건)"
        }
    )

    st.dataframe(
        top_table,
        hide_index=True,
        use_container_width=True
    )

with right:

    st.markdown("**🔻 대여 건수 하위 5일**")

    bottom_table = bottom5[
        ["순위표시", "날짜", "대여건수"]
    ].copy()

    bottom_table["날짜"] = (
        bottom_table["날짜"].dt.strftime("%Y-%m-%d")
    )

    bottom_table = bottom_table.rename(
        columns={
            "순위표시": "순위",
            "대여건수": "대여 건수(건)"
        }
    )

    st.dataframe(
        bottom_table,
        hide_index=True,
        use_container_width=True
    )


# =========================================================
# 12. 이상치 목록
# =========================================================
st.divider()

st.header("3. IQR 기준 이상치 분석")

st.markdown(
    """
    IQR 방식은 데이터의 1사분위수(Q1)와 3사분위수(Q3)를 이용해
    일반적인 범위를 벗어난 값을 이상치로 판별하는 방법입니다.
    """
)

iqr_c1, iqr_c2, iqr_c3 = st.columns(3)

iqr_c1.metric(
    "1사분위수(Q1)",
    f"{q1:,.0f}건"
)

iqr_c2.metric(
    "3사분위수(Q3)",
    f"{q3:,.0f}건"
)

iqr_c3.metric(
    "IQR",
    f"{iqr:,.0f}건"
)

st.write(
    f"이상치 판정 범위: {lower_bound:,.0f}건 미만 "
    f"또는 {upper_bound:,.0f}건 초과"
)

if outliers.empty:

    st.success(
        "IQR 기준으로 판별된 이상치가 없습니다."
    )

else:

    st.warning(
        f"IQR 기준으로 총 {len(outliers)}개의 이상치가 발견되었습니다."
    )

    outlier_table = outliers[
        ["날짜", "대여건수"]
    ].copy()

    outlier_table["날짜"] = (
        outlier_table["날짜"].dt.strftime("%Y-%m-%d")
    )

    outlier_table = outlier_table.rename(
        columns={
            "대여건수": "대여 건수(건)"
        }
    )

    st.dataframe(
        outlier_table,
        hide_index=True,
        use_container_width=True
    )


# =========================================================
# 13. 그래프 2: 강수량과 대여 건수의 관계
# =========================================================
st.divider()

st.header("4. 강수량과 따릉이 대여 건수의 관계")

st.markdown(
    """
    산점도에서 점 하나는 하루의 관측값을 의미합니다.

    - 가로축: 하루 강수량(mm)
    - 세로축: 따릉이 대여 건수(건)
    - 빨간색 선: 강수량과 대여 건수의 선형 회귀선
    """
)

if (
    len(rain_valid) < 2
    or not np.isfinite(rain_slope)
):

    st.warning(
        "강수량 자료가 충분하지 않아 회귀분석을 계산할 수 없습니다."
    )

else:

    line_x = np.linspace(
        float(x_rain.min()),
        float(x_rain.max()),
        100
    )

    line_y = (
        rain_slope * line_x + rain_intercept
    )

    fig_rain = go.Figure()

    # 실제 관측값
    fig_rain.add_trace(
        go.Scatter(
            x=x_rain,
            y=y_rain,
            mode="markers",
            name="실제 관측값",
            marker=dict(
                size=9,
                opacity=0.75,
                color="#2878D0"
            ),
            customdata=rain_valid["날짜"].dt.strftime(
                "%Y년 %m월 %d일"
            ),
            hovertemplate=(
                "날짜: %{customdata}"
                "<br>강수량: %{x:.1f}mm"
                "<br>대여 건수: %{y:,.0f}건"
                "<extra></extra>"
            )
        )
    )

    # 회귀선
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
                "회귀선 예측값: %{y:,.0f}건"
                "<extra></extra>"
            )
        )
    )

    fig_rain.update_layout(
        title="하루 강수량과 따릉이 대여 건수의 관계",
        xaxis_title="하루 강수량(mm)",
        yaxis_title="따릉이 대여 건수(건)",
        height=570,
        hovermode="closest",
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

    # 회귀분석 수치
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
        rain_direction = "감소"
    elif rain_slope > 0:
        rain_direction = "증가"
    else:
        rain_direction = "거의 변하지 않음"

    st.info(
        f"회귀식: 예측 대여 건수 = "
        f"{rain_slope:,.2f} × 강수량(mm) + {rain_intercept:,.2f}\n\n"
        f"강수량이 1mm 증가할 때 회귀선의 예측 대여 건수는 "
        f"약 {abs(rain_slope):,.0f}건 {rain_direction}하는 관계입니다.\n\n"
        f"결정계수 R²={rain_r2:.3f}으로, "
        f"강수량 하나로 설명되는 대여 건수 변동은 "
        f"약 {rain_r2 * 100:.1f}%입니다."
    )


# =========================================================
# 14. 분석에 사용된 자료와 한계
# =========================================================
st.divider()

st.header("5. 분석 시 주의할 점")

st.markdown(
    """
    **결측치 처리**
    - 날짜 또는 대여 건수가 없는 따릉이 행은 분석에서 제외했습니다.
    - 강수량 결측치는 0mm로 바꾸지 않았습니다.
    - 강수량이 확인되지 않는 날짜는 강수량 그래프와 강수량 회귀분석에서 제외했습니다.

    **이상치 처리**
    - IQR 방식으로 이상치를 판별했습니다.
    - 이상치는 삭제하지 않고 그래프에 주황색 마름모로 표시했습니다.
    - 상위 5일과 하위 5일은 이상치 여부와 별개로 대여 건수 순위에 따라 표시했습니다.

    **분석의 한계**
    - 회귀분석은 상관관계를 보여 줄 뿐 인과관계를 증명하지 않습니다.
    - 기온, 요일, 주말·공휴일, 계절 등의 다른 요인은 이번 분석에 포함하지 않았습니다.
    - 시간별 강수량 자료에 관측 누락이 있다면 하루 강수량 합계가 실제와 다를 수 있습니다.
    - 대여 건수는 이용률(비율)이 아니라 실제 대여 건수입니다.
    """
)

with st.expander("분석에 사용된 파일과 데이터 확인"):

    st.write(
        f"따릉이 파일: `{os.path.basename(bike_path)}`"
    )

    st.write(
        f"강수량 파일: `{os.path.basename(rain_path)}`"
    )

    st.write(
        f"강수량 자료 유형: {rain_type}"
    )

    st.write(
        f"따릉이 날짜 수: {len(bike):,}일"
    )

    st.write(
        f"강수량 자료 날짜 수: {len(rain_daily):,}일"
    )

    st.write(
        f"강수량과 대여 건수가 함께 있는 날짜: {len(rain_valid):,}일"
    )

    st.write(
        f"IQR 기준 이상치: {len(outliers):,}일"
    )

st.caption(
    "분석 방법: 최소제곱법 단순 선형회귀 및 IQR 이상치 판별"
)
