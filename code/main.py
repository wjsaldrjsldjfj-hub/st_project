import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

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
    "서울의 날짜별 따릉이 대여 건수와 기상청 시간별 강수량 자료를 결합해 "
    "날짜에 따른 대여량 변화와 강수량·대여량의 관계를 회귀분석으로 살펴봅니다."
)

# ---------------------------------------------------------
# 데이터 파일 찾기
# 두 CSV 파일을 main.py와 같은 폴더에 넣어야 합니다.
# ---------------------------------------------------------
BIKE_FILENAME = "서울특별시 공공자전거 일별 대여건수_26.1-6.csv"
RAIN_FILENAME = "OBS_ASOS_TIM_20261127133619.csv"


def find_data_file(exact_name, patterns, required_columns):
    """파일명이 달라도 CSV의 실제 열 이름을 확인해 찾습니다."""
    # 현재 실행 폴더 및 하위 폴더까지 탐색
    search_roots = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    candidates = []

    if os.path.exists(exact_name):
        candidates.append(exact_name)

    for root in search_roots:
        for pattern in patterns:
            candidates.extend(glob.glob(os.path.join(root, pattern), recursive=True))
        candidates.extend(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))

    # 중복 경로 제거
    candidates = list(dict.fromkeys(candidates))

    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            # CSV 헤더만 읽어서 데이터 종류를 판별
            header = pd.read_csv(path, encoding="cp949", nrows=0).columns.tolist()
            if all(col in header for col in required_columns):
                return path
        except Exception:
            try:
                header = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns.tolist()
                if all(col in header for col in required_columns):
                    return path
            except Exception:
                continue
    return None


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
            "따릉이 CSV를 찾지 못했습니다. 프로젝트에 대여일자와 대여건수 열이 있는 CSV를 업로드해 주세요. "
            "파일 이름은 달라도 됩니다."
        )
    if rain_path is None:
        raise FileNotFoundError(
            "시간별 강수량 CSV를 찾지 못했습니다. 프로젝트에 일시와 강수량(mm) 열이 있는 CSV를 업로드해 주세요. "
            "파일 이름은 달라도 됩니다."
        )

    # 서울시 일별 따릉이 대여 건수
    bike = pd.read_csv(bike_path, encoding="cp949")
    required_bike = ["대여일자", "대여건수"]
    missing_bike = [c for c in required_bike if c not in bike.columns]
    if missing_bike:
        raise ValueError("따릉이 파일에 필요한 열이 없습니다: " + ", ".join(missing_bike))

    bike = bike[required_bike].copy()
    bike["날짜"] = pd.to_datetime(bike["대여일자"], errors="coerce")
    bike["대여건수"] = pd.to_numeric(bike["대여건수"], errors="coerce")
    bike = bike.dropna(subset=["날짜", "대여건수"])
    bike["날짜"] = bike["날짜"].dt.normalize()
    bike = bike.groupby("날짜", as_index=False)["대여건수"].sum()
    bike = bike.sort_values("날짜").reset_index(drop=True)

    # 기상청 시간별 강수량
    rain = pd.read_csv(rain_path, encoding="cp949")
    required_rain = ["일시", "강수량(mm)"]
    missing_rain = [c for c in required_rain if c not in rain.columns]
    if missing_rain:
        raise ValueError("기상청 파일에 필요한 열이 없습니다: " + ", ".join(missing_rain))

    rain = rain[required_rain].copy()
    rain["관측시각"] = pd.to_datetime(rain["일시"], errors="coerce")
    rain["강수량(mm)"] = pd.to_numeric(rain["강수량(mm)"], errors="coerce")
    rain = rain.dropna(subset=["관측시각"])
    rain["날짜"] = rain["관측시각"].dt.normalize()

    # 하루 중 유효한 강수량 관측값을 합산합니다.
    # 하루의 강수량이 모두 결측이면 0으로 바꾸지 않고 결측으로 남깁니다.
    rain_daily = (
        rain.groupby("날짜")
        .agg(
            **{
                "강수량(mm)": ("강수량(mm)", lambda s: s.sum(min_count=1)),
                "유효 시간 관측 수": ("강수량(mm)", "count"),
                "시간 자료 행 수": ("강수량(mm)", "size"),
            }
