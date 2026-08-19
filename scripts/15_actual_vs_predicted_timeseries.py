"""
최종 모델(XGBoost, GridSearchCV 튜닝)의 예측값을 실제값과 겹쳐서 시계열로 그리고,
오차(|실제-예측|)가 가장 큰 날 5개를 표시한다.

⚠️ 런던 프로젝트의 동일한 차트와 달리 test만 따로 그리지 않는다 — 이 프로젝트는
train_test_split으로 731일을 무작위 8:2 분할했기 때문에 test(147일)가 2011~2012년 전체에
흩어져 있어(연속된 한 해가 아님), test만 이으면 선이 실제 시간 순서와 무관하게 뚝뚝
끊긴다. 대신 13_xgb_tuned_full_predict_residuals.py가 만든 731일 전체(train+test) 예측을
이어서 그리고, 마커 색으로 train/test를 구분한다.
13_xgb_tuned_full_predict_residuals.py가 만든 outputs/model/xgb_tuned_full_predict_residuals.csv를
읽어서 그린다 (재학습 없음).
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_PATH = Path(__file__).resolve().parent.parent / "outputs" / "model" / "xgb_tuned_full_predict_residuals.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "model"

SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES_ACTUAL = "#2a78d6"    # categorical slot 1 blue
SERIES_PRED = "#eb6834"      # categorical slot 2 orange
TEST_MARK = "#1baf7a"        # categorical slot 3 aqua — test로 뽑힌 날 표시용
TOP_N = 5


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["dteday"] = pd.to_datetime(df["dteday"])
    return df.sort_values("dteday").reset_index(drop=True)


def plot_actual_vs_predicted(df: pd.DataFrame, out_path: Path):
    top5 = df.reindex(df["abs_diff"].sort_values(ascending=False).index).head(TOP_N)
    test_df = df[df["split"] == "test"]

    fig, ax = plt.subplots(figsize=(13, 6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.plot(df["dteday"], df["cnt"], color=SERIES_ACTUAL, linewidth=1.3, label="실제값 (cnt)", zorder=3)
    ax.plot(df["dteday"], df["predicted"], color=SERIES_PRED, linewidth=1.1, linestyle="--",
            label="예측값 (XGBoost 튜닝)", alpha=0.85, zorder=3)
    ax.scatter(test_df["dteday"], test_df["cnt"], s=8, color=TEST_MARK, alpha=0.6, zorder=4,
               label="test로 뽑힌 날 (무작위 20%)")

    ax.scatter(top5["dteday"], top5["cnt"], s=70, facecolor="none", edgecolor=PRIMARY_INK,
               linewidth=1.8, zorder=6, label=f"오차 상위 {TOP_N}일")

    ymax = max(df["cnt"].max(), df["predicted"].max())
    ax.set_ylim(top=ymax * 1.2)

    top5_sorted = top5.sort_values("dteday")
    prev_date = None
    stack_level = 0
    for _, row in top5_sorted.iterrows():
        if prev_date is not None and abs((row["dteday"] - prev_date).days) <= 30:
            stack_level += 1
        else:
            stack_level = 0
        prev_date = row["dteday"]

        above = stack_level % 2 == 0
        x_nudge = 30 if above else -30
        y_offset = 16 if above else -34
        va = "bottom" if above else "top"
        ax.annotate(
            f"{row['dteday'].strftime('%Y-%m-%d')}\n(오차 {row['diff']:+,.0f})",
            xy=(row["dteday"], row["cnt"]),
            xytext=(x_nudge, y_offset), textcoords="offset points",
            ha="center", va=va, fontsize=8.5, color=PRIMARY_INK,
            arrowprops=dict(arrowstyle="-", color=BASELINE, linewidth=1),
        )

    ax.set_title(
        "2011~2012년 실제 대여량 vs 최종 모델(XGBoost 튜닝) 예측값 (731일 전체)",
        fontsize=14.5, color=PRIMARY_INK, pad=14, loc="left",
    )
    ax.set_xlabel("날짜", fontsize=11, color=SECONDARY_INK)
    ax.set_ylabel("총 대여 건수 (cnt)", fontsize=11, color=SECONDARY_INK)

    ax.grid(axis="y", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(BASELINE)
    ax.tick_params(colors=MUTED_INK, labelsize=9)

    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=SECONDARY_INK)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    return top5


if __name__ == "__main__":
    df = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "actual_vs_predicted_full.png"
    top5 = plot_actual_vs_predicted(df, out_path)

    print(f"731일(train+test) 실제값 vs 예측값 시계열 저장 완료: {out_path}")
    print(f"\n오차(|실제-예측|) 상위 {TOP_N}일:")
    print(
        top5[["dteday", "cnt", "predicted", "diff", "split"]]
        .assign(dteday=lambda d: d["dteday"].dt.strftime("%Y-%m-%d"))
        .to_string(index=False)
    )
