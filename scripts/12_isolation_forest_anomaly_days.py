"""
day.csv에서 기온/체감온도/습도/풍속/날씨등급/대여량을 함께 보고 IsolationForest로
평소와 다른 "이상한 날"을 탐지한다. 전체의 약 5%(contamination=0.05)를 이상치로 잡는다.
탐지만 수행하며, 원본 데이터나 다른 산출물은 건드리지 않는다 (읽기 전용).
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "anomaly"

FEATURES = ["temp", "atemp", "hum", "windspeed", "weathersit", "cnt"]
FEATURE_LABELS = {
    "temp": "기온", "atemp": "체감온도", "hum": "습도",
    "windspeed": "풍속", "weathersit": "날씨등급", "cnt": "대여량",
}
CONTAMINATION = 0.05
RANDOM_STATE = 42
N_ESTIMATORS = 300
Z_THRESHOLD = 1.5  # 이 값 이상 벗어난 feature만 "이유"에 포함


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def detect_anomalies(df: pd.DataFrame):
    X = df[FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=N_ESTIMATORS, contamination=CONTAMINATION, random_state=RANDOM_STATE,
    )
    pred = model.fit_predict(X_scaled)  # -1: 이상치, 1: 정상
    score = model.decision_function(X_scaled)  # 낮을수록 더 이상함

    z = pd.DataFrame(X_scaled, columns=FEATURES, index=df.index)

    result = df[["dteday", "season"] + FEATURES].copy()
    result["anomaly_score"] = score
    result["is_anomaly"] = pred == -1

    def reason(row_idx: int) -> str:
        z_row = z.loc[row_idx]
        drivers = z_row[z_row.abs() >= Z_THRESHOLD].sort_values(key=lambda s: -s.abs())
        if drivers.empty:
            drivers = z_row.reindex(z_row.abs().sort_values(ascending=False).index[:2])
        parts = []
        for feat, val in drivers.items():
            direction = "매우 높음" if val > 0 else "매우 낮음"
            parts.append(f"{FEATURE_LABELS[feat]} {direction}(z={val:+.1f})")
        return ", ".join(parts)

    result["이유"] = [reason(i) for i in result.index]
    return result


if __name__ == "__main__":
    df = load_data()
    result = detect_anomalies(df)

    anomalies = result[result["is_anomaly"]].sort_values("anomaly_score")

    print(f"전체 {len(df)}건 중 이상치 {len(anomalies)}건 "
          f"({len(anomalies) / len(df) * 100:.1f}%, contamination={CONTAMINATION})\n")
    print(
        anomalies[["dteday", "season", "temp", "atemp", "hum", "windspeed",
                   "weathersit", "cnt", "anomaly_score", "이유"]]
        .to_string(index=False)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "isolation_forest_anomaly_days.csv"
    anomalies.to_csv(out_path, index=False)
    print(f"\n저장 완료: {out_path}")
