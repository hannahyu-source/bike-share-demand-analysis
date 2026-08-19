"""
06/07/08이 만든 3개 모델(선형회귀/랜덤포레스트/XGBoost)을 동일한 train/test 분할
(test_size=0.2, random_state=42)로 학습한 뒤, 같은 모델을 (1) train 자기 자신(학습에 쓴
데이터, in-sample)과 (2) test(한 번도 못 본 데이터, out-of-sample) 양쪽에 적용해
RMSE/MAE/R²를 나란히 비교한다.

목적: train 성능과 test 성능의 격차가 크면 "모델이 학습 데이터의 세부 패턴을 외웠을 뿐,
새로운 데이터로는 잘 일반화하지 못한다"(과적합)는 뜻이다. 06/07/08과 동일한 입력 변수
(11개, casual/registered 제외)·하이퍼파라미터를 사용한다.
"""
import sys
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "model"

TARGET = "cnt"
LEAKY_COLUMNS = ["casual", "registered"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 300


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    drop_columns = ["instant", "dteday", TARGET] + LEAKY_COLUMNS
    X = df.drop(columns=drop_columns)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def score(y_true, y_pred):
    return {
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def run_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    train_scores = score(y_train, model.predict(X_train))
    test_scores = score(y_test, model.predict(X_test))
    return {
        "모델": name,
        "RMSE_train": train_scores["RMSE"],
        "RMSE_test": test_scores["RMSE"],
        "MAE_train": train_scores["MAE"],
        "MAE_test": test_scores["MAE"],
        "R2_train": train_scores["R2"],
        "R2_test": test_scores["R2"],
    }


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    rows = [
        run_model("선형회귀", LinearRegression(), X_train, y_train, X_test, y_test),
        run_model(
            "랜덤포레스트",
            RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1),
            X_train, y_train, X_test, y_test,
        ),
        run_model(
            "XGBoost",
            XGBRegressor(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1),
            X_train, y_train, X_test, y_test,
        ),
    ]
    result = pd.DataFrame(rows)
    result["RMSE_격차(test-train)"] = result["RMSE_test"] - result["RMSE_train"]
    result["R2_격차(train-test)"] = result["R2_train"] - result["R2_test"]

    pd.set_option("display.width", 160)
    print(f"학습/테스트 분할: {len(X_train)} / {len(X_test)} (test_size={TEST_SIZE}, random_state={RANDOM_STATE})")
    print(result.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "train_vs_test_performance.csv"
    result.to_csv(out_path, index=False)
    print(f"\n저장 위치: {out_path}")
