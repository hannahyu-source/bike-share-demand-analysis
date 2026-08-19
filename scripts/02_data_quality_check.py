"""
day.csv의 데이터 품질을 점검한다.
1) 컬럼별 결측치 개수/비율
2) 중복값 (전체 행 완전 중복 + 고유해야 할 키 컬럼(instant, dteday) 기준 중복)
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import pandas as pd
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "quality"
KEY_COLUMNS = ["instant", "dteday"]

# UCI Bike Sharing Dataset 공식 문서 기준 컬럼 설명
DATA_DICTIONARY = {
    "instant": "레코드 순번(인덱스 역할의 일련번호)",
    "dteday": "날짜 (YYYY-MM-DD)",
    "season": "계절 (1=봄, 2=여름, 3=가을, 4=겨울)",
    "yr": "연도 (0=2011년, 1=2012년)",
    "mnth": "월 (1~12)",
    "holiday": "공휴일 여부 (0=평일, 1=공휴일)",
    "weekday": "요일 (0=일요일 ~ 6=토요일)",
    "workingday": "근무일 여부 (0=주말/공휴일, 1=근무일)",
    "weathersit": "날씨 상태 (1=맑음/약간 흐림, 2=안개/흐림, 3=약한 눈·비, 4=폭우/폭설 등 악천후)",
    "temp": "정규화된 기온 (섭씨 기준 (t-t_min)/(t_max-t_min)로 스케일링, 원래 범위 -8~39도)",
    "atemp": "정규화된 체감온도 (범위 -16~50도 기준 스케일링)",
    "hum": "정규화된 습도 (0~1, 실제 습도를 100으로 나눈 값)",
    "windspeed": "정규화된 풍속 (0~1, 실제 풍속을 67로 나눈 값)",
    "casual": "비회원(당일 대여) 자전거 대여 건수",
    "registered": "회원(등록) 자전거 대여 건수",
    "cnt": "전체 자전거 대여 건수 (casual + registered)",
}


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def check_missing(df: pd.DataFrame) -> pd.DataFrame:
    n_missing = df.isnull().sum()
    pct_missing = (n_missing / len(df) * 100).round(2)
    result = pd.DataFrame({
        "column": df.columns,
        "n_missing": n_missing.values,
        "pct_missing": pct_missing.values,
    })

    print("[결측치]")
    print(result.to_string(index=False))
    total_missing = n_missing.sum()
    print("결측치 없음." if total_missing == 0 else f"총 결측치 개수: {total_missing}")

    return result


def check_duplicates(df: pd.DataFrame) -> dict:
    full_dup_mask = df.duplicated(keep=False)
    full_dup = df[full_dup_mask]

    print("\n[중복값]")
    print(f"전체 컬럼 기준 완전 중복 행 개수: {full_dup_mask.sum()}")

    key_dup_frames = {}
    for col in KEY_COLUMNS:
        if col not in df.columns:
            continue
        dup_mask = df[col].duplicated(keep=False)
        key_dup_frames[col] = df[dup_mask]
        print(f"'{col}' 컬럼 기준 중복 값 개수: {dup_mask.sum()}")

    if full_dup_mask.sum() == 0 and all(v.empty for v in key_dup_frames.values()):
        print("중복값 없음.")

    return {"full": full_dup, **key_dup_frames}


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in df.columns if c not in DATA_DICTIONARY]
    if missing:
        raise ValueError(f"DATA_DICTIONARY에 설명이 없는 컬럼: {missing}")
    return pd.DataFrame({
        "column": df.columns,
        "description": [DATA_DICTIONARY[c] for c in df.columns],
    })


if __name__ == "__main__":
    df = load_data()
    print(f"전체 행 개수: {len(df)}\n")

    missing_result = check_missing(df)
    dup_results = check_duplicates(df)
    data_dictionary = build_data_dictionary(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    missing_result.to_csv(OUTPUT_DIR / "day_missing_values.csv", index=False)
    for name, frame in dup_results.items():
        frame.to_csv(OUTPUT_DIR / f"day_duplicates_{name}.csv", index=False)
    data_dictionary.to_csv(OUTPUT_DIR / "day_data_dictionary.csv", index=False)
    print(f"\n데이터 사전 저장 완료: {OUTPUT_DIR / 'day_data_dictionary.csv'}")
