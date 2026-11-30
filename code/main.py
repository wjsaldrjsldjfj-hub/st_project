d1.metric("기울기", f"{date_slope:,.2f}건/일")
d2.metric("절편", f"{date_intercept:,.2f}")
d3.metric("상관계수", f"{date_r:.3f}")
d4.metric("결정계수 R²", f"{date_r2:.3f}")

st.info(
    f"회귀식: 대여 건수 예측값 = {date_slope:,.2f} × 경과일 + {date_intercept:,.2f}\n\n"
    f"분석 기간이 하루 지날 때마다 회귀선의 예측 대여 건수는 평균적으로 약 "
    f"{date_slope:,.0f}건 증가하는 추세입니다. 결정계수 R²={date_r2:.3f}은 "
    "이 선형 추세가 날짜별 대여 건수 변동의 약 "
    f"{date_r2 * 100:.1f}%를 설명한다는 뜻입니다. 이는 날짜에 따른 추세이며, "
    "기온이나 계절 등 다른 원인을 구분해 설명하는 결과는 아닙니다."
)

st.divider()

# ---------------------------------------------------------
# 그래프 2. 강수량과 대여 건수 산점도 + 회귀선
# ---------------------------------------------------------
st.header("2. 강수량과 따릉이 대여 건수의 관계")
st.markdown(
    "**무엇을 보여 주나요?** 가로축은 하루 동안 관측된 시간별 강수량의 합계(mm), "
    "세로축은 같은 날짜의 따릉이 대여 건수입니다. 점 하나가 하루를 뜻하며, "
    "회귀선은 두 값 사이의 전체적인 선형 관계를 나타냅니다."
)

line_x = np.linspace(float(x_rain.min()), float(x_rain.max()), 100)
line_y = rain_slope * line_x + rain_intercept

fig_rain = go.Figure()
fig_rain.add_trace(
    go.Scatter(
        x=x_rain,
        y=y_rain,
        mode="markers",
        name="실제 관측값",
        marker=dict(size=9, opacity=0.78),
        customdata=rain_valid["날짜"].dt.strftime("%Y년 %m월 %d일"),
        hovertemplate=(
            "날짜: %{customdata}<br>하루 강수량 합계: %{x:.1f}mm"
            "<br>따릉이 대여 건수: %{y:,.0f}건<extra></extra>"
        )
    )
)
fig_rain.add_trace(
    go.Scatter(
        x=line_x,
        y=line_y,
        mode="lines",
        name="선형 회귀선",
        line=dict(color="#E45756", width=3),
        hovertemplate="회귀선 예측 대여 건수: %{y:,.0f}건<extra></extra>"
    )
)
fig_rain.update_layout(
    title="하루 강수량과 따릉이 대여 건수의 관계",
    xaxis_title="하루 강수량 합계(mm)",
    yaxis_title="따릉이 대여 건수(건)",
    height=570,
    hovermode="closest",
    legend=dict(orientation="h", y=1.12, x=0),
    margin=dict(l=20, r=25, t=85, b=65),
    xaxis=dict(rangemode="tozero", gridcolor="#E8EDF3"),
    yaxis=dict(tickformat=",d", rangemode="tozero", gridcolor="#E8EDF3")
)
st.plotly_chart(fig_rain, use_container_width=True)

st.markdown("**강수량과 대여 건수의 회귀분석 결과**")
r1, r2, r3, r4 = st.columns(4)
r1.metric("회귀계수(기울기)", f"{rain_slope:,.2f}")
r2.metric("절편", f"{rain_intercept:,.2f}")
r3.metric("상관계수", f"{rain_r:.3f}")
r4.metric("결정계수 R²", f"{rain_r2:.3f}")

st.info(
    f"회귀식: 대여 건수 예측값 = {rain_slope:,.2f} × 강수량(mm) + {rain_intercept:,.2f}\n\n"
    f"상관계수는 {rain_r:.3f}으로 약한 음의 상관관계를 보입니다. 회귀선 기준으로는 "
    f"강수량이 1mm 증가할 때 예측 대여 건수가 약 {abs(rain_slope):,.0f}건 감소하는 관계입니다. "
    f"결정계수 R²={rain_r2:.3f}이므로 강수량 하나로 설명되는 대여 건수 변동은 약 "
    f"{rain_r2 * 100:.1f}%입니다. 따라서 강수량만으로 따릉이 대여 건수를 충분히 설명할 수 없습니다."
)

# ---------------------------------------------------------
# 분석 시 주의할 점
# ---------------------------------------------------------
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
