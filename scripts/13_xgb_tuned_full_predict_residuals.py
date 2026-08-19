"""
최종 모델(outputs/model/xgb_tuned_best_params.json의 튜닝된 XGBoost, README 기준 성능 1위)을
06/07/08/10과 동일한 train/test 분할로 재학습한 뒤, 731일 전체(train+test)에 대해 cnt를 예측하고
실제값과의 차이(잔차)가 가장 큰 날 10개를 찾는다.
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import json
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
BEST_PARAMS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "model" / "xgb_tuned_best_params.json"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "model"

TARGET = "cnt"
LEAKY_COLUMNS = ["casual", "registered"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_N = 10


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


if __name__ == "__main__":
    df = load_data()
    best_params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))

    drop_columns = ["instant", "dteday", TARGET] + LEAKY_COLUMNS
    X = df.drop(columns=drop_columns)
    y = df[TARGET]

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    split = pd.Series("test", index=df.index)
    split.loc[idx_train] = "train"

    model = XGBRegressor(**best_params, random_state=RANDOM_STATE, n_jobs=1)
    model.fit(X_train, y_train)

    pred_all = model.predict(X)

    result = df[["dteday", TARGET]].copy()
    result["predicted"] = pred_all.round(1)
    result["diff"] = (result[TARGET] - result["predicted"]).round(1)
    result["abs_diff"] = result["diff"].abs()
    result["split"] = split

    top = result.sort_values("abs_diff", ascending=False).head(TOP_N)

    print(f"731일 전체 예측 완료 (train={sum(split=='train')}, test={sum(split=='test')})")
    print(f"\n실제-예측 차이가 가장 큰 {TOP_N}일:")
    print(top[["dteday", TARGET, "predicted", "diff", "split"]].to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "xgb_tuned_full_predict_residuals.csv"
    result.sort_values("abs_diff", ascending=False).to_csv(out_path, index=False)
    print(f"\n저장 완료: {out_path}")
