"""
README/소셜 미리보기용 배너 이미지 생성 (1280x640, GitHub 권장 OG 이미지 크기).
런던 프로젝트와 동일한 톤/구성으로 만들되, 이 프로젝트의 실제 결과(최종 모델=XGBoost 튜닝,
731일 전체 무작위 8:2 분할)에 맞춰 텍스트와 차트를 채운다. 일회성 자산 생성 스크립트라
scripts/ 파이프라인 번호에는 포함하지 않는다.
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = Path(__file__).resolve().parent / "social_preview.png"

SURFACE = "#0d1117"
PANEL = "#161b22"
PRIMARY_INK = "#f0f6fc"
SECONDARY_INK = "#c9d1d9"
MUTED_INK = "#8b949e"
SERIES_ACTUAL = "#58a6ff"
SERIES_PRED = "#ff9f5a"
ACCENT = "#3fb950"

df = pd.read_csv(ROOT / "outputs" / "model" / "xgb_tuned_full_predict_residuals.csv")
df["dteday"] = pd.to_datetime(df["dteday"])
df = df.sort_values("dteday")

fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
fig.patch.set_facecolor(SURFACE)

ax_text = fig.add_axes([0.04, 0.08, 0.36, 0.86])
ax_text.set_facecolor(SURFACE)
ax_text.axis("off")
ax_text.text(0, 0.92, "Bike Share Demand", fontsize=28, color=PRIMARY_INK, weight="bold", va="top")
ax_text.text(0, 0.80, "Analysis (D.C.)", fontsize=28, color=PRIMARY_INK, weight="bold", va="top")
ax_text.text(0, 0.66, "2011~2012년 일별 대여량 예측", fontsize=15, color=SECONDARY_INK, va="top")

ax_text.text(0, 0.46, "최종 모델: XGBoost (튜닝)", fontsize=15, color=ACCENT, weight="bold", va="top")
ax_text.text(0, 0.37, "R² = 0.890   RMSE = 664.6", fontsize=13, color=SECONDARY_INK, va="top")
ax_text.text(0, 0.24, "무작위 8:2 분할에서는 트리모델이 우세\n(런던의 시간분할 결과와 정반대 — README 참고)",
             fontsize=10.5, color=MUTED_INK, va="top", linespacing=1.6)

ax = fig.add_axes([0.44, 0.14, 0.53, 0.72])
ax.set_facecolor(PANEL)
ax.plot(df["dteday"], df["cnt"], color=SERIES_ACTUAL, linewidth=1.2, label="실제값")
ax.plot(df["dteday"], df["predicted"], color=SERIES_PRED, linewidth=1.0, linestyle="--", label="예측값")
ax.set_title("2011~2012년 실제 vs 예측 (731일)", fontsize=13, color=PRIMARY_INK, loc="left", pad=10)
ax.tick_params(colors=MUTED_INK, labelsize=8)
for spine in ax.spines.values():
    spine.set_color("#30363d")
ax.grid(axis="y", color="#30363d", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=SECONDARY_INK)

fig.savefig(OUT_PATH, facecolor=SURFACE)
plt.close(fig)
print(f"저장 완료: {OUT_PATH}")
