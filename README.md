# 🚲 자전거 대여량(cnt) 예측 분석

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-2.3.3-150458.svg)](https://pandas.pydata.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-1.9.0-f89939.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.3.0-2e7d32.svg)](https://xgboost.readthedocs.io/)

![Bike Share Demand Analysis](./assets/social_preview.png)

UCI Bike Sharing Dataset(`day.csv`, 2011~2012년 일별 자전거 대여 기록 731건)으로 날씨·계절·시간 요인이
자전거 대여량에 미치는 영향을 분석하고, 총 대여 건수(`cnt`)를 예측하는 회귀 모델을 만든 프로젝트다.

데이터 로드부터 품질 점검, EDA, 3개 모델 비교, 하이퍼파라미터 튜닝, 결과 해석까지 전 과정을
**[Claude Code](https://claude.com/product/claude-code)**(CLI 기반 AI 코딩 에이전트)와의 대화형 세션으로
수행했다. 이 저장소는 분석 결과뿐 아니라, **Claude Code를 이용해 데이터 분석 워크플로우를 어떻게
설계·실행·검증했는지**를 함께 보여주기 위해 정리했다.

> 실제 작업 과정: [`docs/CLAUDE_CODE_WORKFLOW.md`](./docs/CLAUDE_CODE_WORKFLOW.md) ·
> 상세 분석 리포트: [`REPORT.md`](./REPORT.md)

## 핵심 결과

동일한 입력 변수(11개, `casual`/`registered` 제외)와 동일한 train/test 분할(8:2, random_state=42)로
세 모델을 비교했다.

| 모델 | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---:|---:|---:|
| 선형회귀 | 831.3 | 617.4 | 0.828 |
| 랜덤포레스트 (n=300) | 674.2 | 426.2 | 0.887 |
| XGBoost (n=300) | 672.6 | 457.1 | 0.887 |
| **XGBoost (GridSearchCV 튜닝) — 최종 모델** | **664.6** | **437.6** | **0.890** |

- 트리 기반 모델이 선형회귀보다 뚜렷이 우수, 랜덤포레스트와 XGBoost는 거의 동률
- 최종 모델(XGBoost 튜닝) 변수 중요도 1위는 `yr`(34.5%), 2~3위는 `season`(19.9%)·`temp`(17.7%)
- ⚠️ `yr`은 2011/2012 두 값뿐인 더미변수라 트리 모델이 그 범위 밖(2013년 이후)으로 외삽하지 못함 —
  자세한 한계는 [REPORT.md #5](./REPORT.md#5-한계-및-향후-과제) 참고

## Train vs Test 성능 격차 (참고: 런던 프로젝트와의 대조)

같은 저장소 계열의 [런던 프로젝트](https://github.com/hannahyu-source/london-bike-share-demand-analysis/blob/main/REPORT.md)(4.5절)에서
"XGBoost가 train 데이터를 완전히 암기(R²=1.000)했는데 test(다른 연도)에서는 오히려 가장 낮은
성능을 보였다"는 결과가 나온 뒤, 같은 진단을 이 프로젝트(워싱턴)의 3개 베이스라인 모델에도
적용해봤다([`scripts/14_train_vs_test_performance.py`](./scripts/14_train_vs_test_performance.py),
06/07/08과 동일한 입력변수·`train_test_split(test_size=0.2, random_state=42)` 사용).

| 모델 | RMSE train | RMSE test | R² train | R² test |
|---|---:|---:|---:|---:|
| 선형회귀 | 875.1 | 831.3 | 0.791 | 0.828 |
| 랜덤포레스트 | 254.6 | 674.2 | 0.982 | 0.887 |
| **XGBoost** | **0.12** (R²=1.000) | 672.6 | **1.000** | 0.887 |

⚠️ **런던과 정반대 시사점**: 워싱턴에서도 XGBoost는 train을 사실상 암기했지만(R²=1.000),
test 성능은 랜덤포레스트와 동률로 **가장 좋다**(R²=0.887, 위 "핵심 결과" 표와 동일). 런던
(암기 모델이 test에서 가장 나쁨)과 정확히 반대다. 차이는 **test 데이터의 성격**에 있다:

- **워싱턴**: `train_test_split`으로 731일을 무작위 섞어 8:2로 나눴다 — test(147일)는 train과
  **같은 2011~2012년, 같은 분포**에서 무작위로 뽑힌 날들이다. 모델이 특정 날을 암기했어도,
  test의 각 날 근처에는 비슷한 조건의 train 날짜가 있어서 암기가 "그럭저럭 통한다."
- **런던**: train=2015년 전체, test=2016년 전체로 **연도 자체가 분할 기준**이다(진짜 미래
  예측 시나리오). 2016년의 특정 조합(예: 2015에 없던 눈 오는 날)은 2015년의 어떤 기억으로도
  대응이 안 돼서, 암기가 그대로 성능 저하로 이어진다.

**결론**: "train R²=1.000(암기)"은 그 자체로는 좋은 신호도 나쁜 신호도 아니다. **test 데이터가
train과 같은 분포에서 온 무작위 표본인지, 아니면 진짜 시간적으로 미래(다른 분포)인지**에 따라
암기가 무해할 수도, 치명적일 수도 있다. 참고로 선형회귀는 이례적으로 test R²(0.828)가 train
R²(0.791)보다 높은데, 이는 무작위 8:2 분할에서 우연히 test 쪽에 "맞히기 쉬운" 날들이 더 많이
들어갔기 때문으로 보인다(표본이 731일로 크지 않아 분할에 따라 이런 노이즈가 생길 수 있음) —
일반적으로 test가 train보다 잘 나오는 게 정상은 아니다.

## 주요 시각화

| 온도 vs 대여량 | 날씨등급별 대여량 |
|---|---|
| ![temp-cnt](./outputs/eda/temp_cnt_scatter.png) | ![weathersit-cnt](./outputs/eda/weathersit_cnt_boxplot.png) |

| 계절 × 요일 평균 대여량 | XGBoost(튜닝) 변수 중요도 |
|---|---|
| ![season-weekday heatmap](./outputs/eda/season_weekday_cnt_heatmap.png) | ![feature importance](./outputs/model/xgb_tuned_feature_importance.png) |

## 이상치 탐지 (Anomaly Detection)

모델링과 별개로 "평소와 다른 날"을 두 가지 기준으로 찾아 대조했다. 하나는 `IsolationForest`로 날씨·
대여량 조합 자체가 나머지 730일과 통계적으로 다른 날을 찾는 방식(731일 중 37일, 5.1% 탐지)이고, 다른
하나는 최종 XGBoost 모델의 예측과 실제값 차이(잔차)가 가장 큰 10일을 찾는 방식이다. 두 목록은
**2012-10-29(허리케인 샌디로 워싱턴 D.C. 연방정부·지하철이 전면 마비된 날, 대여량 22건) 단 하루만
겹쳤다** — 날씨 조합도 극단적이면서 모델의 날씨 기반 예측조차 크게 빗나간, 이중으로 신뢰도 높은
이상치라는 뜻이다. 그 과정에서 2011-03-10의 습도(`hum`) 값이 전체 731일 중 유일하게 `0.000000`으로
기록된 것도 발견했는데, 같은 날 날씨등급이 강수(`weathersit=3`)라 물리적으로 모순돼 데이터 오류로
추정된다 — 원본은 수정하지 않고 처리 방법(선택지별 장단점)만 정리해뒀다. 상세 내용은
[REPORT.md 7절](./REPORT.md#7-이상치-탐지-anomaly-detection) 참고.

## Claude Code로 수행한 작업 과정과 역량

이 프로젝트는 단순히 "AI에게 분석을 맡긴" 것이 아니라, Claude Code를 도구로 활용해 아래를 직접 수행했다.

- **프로젝트 규칙 설계**: 작업 로그 형식·스크립트/산출물 관리 기준을 [`CLAUDE.md`](./CLAUDE.md)로 먼저
  문서화하고, 세션 내내 이 규칙에 따라 로그를 갱신하고 산출물을 분류했다. (`CLAUDE.md`가 설명하는
  `worklogs/YYYY-MM-DD.md` 일자별 작업 로그는 세션 중엔 실제로 쌓였지만, 공개용으로 정리하며 제거했다 —
  이 저장소에는 `worklogs/` 폴더가 없다. 작업 과정 요약은 아래 `docs/CLAUDE_CODE_WORKFLOW.md`로 대체했다.)
- **방법론적 함정 사전 감지**: `casual + registered = cnt` 항등식으로 인한 데이터 누수를 모델 학습 전에
  먼저 짚어냈고, 랜덤포레스트/XGBoost 간 변수 중요도 1위가 다르게 나온 결과를 숨기지 않고 보고했다.
- **결과에 대한 비판적 해석**: `yr` 변수가 1위로 나온 것에 대해 "더미변수 특성상 외삽이 불가능해 미래
  예측에 그대로 쓰면 안 된다"는 한계를 사용자가 지적했고, 이를 워크로그와 리포트에 명시적으로 기록했다.
- **피드백 기반 리팩터링**: `outputs/` 폴더가 평평한 구조라 찾기 어렵다는 피드백을 받아 `quality/eda/model`
  하위 폴더로 재분류하고, 관련 스크립트를 일괄 수정한 뒤 재실행으로 결과가 그대로 재현되는지 검증했다.

실제 사례별 "Claude Code가 한 일"과 "사용자가 판단/결정한 일"을 표로 정리한 문서:
[`docs/CLAUDE_CODE_WORKFLOW.md`](./docs/CLAUDE_CODE_WORKFLOW.md)

## 프로젝트 구조

```
bike-share-demand-analysis/          # 이 저장소의 루트 (clone하면 생기는 폴더명)
├── README.md                        # 이 파일 (프로젝트 개요)
├── REPORT.md                        # 상세 분석 리포트
├── CLAUDE.md                        # 이 프로젝트에서 사용한 Claude Code 작업 규칙
├── requirements.txt
├── data/
│   └── day.csv                      # UCI Bike Sharing Dataset (일별)
├── scripts/                         # 재실행 가능한 분석 파이프라인 (01~15 순서로 실행)
│   ├── 01_load_data.py              # 데이터 로드, 기본 정보 확인, 컬럼정보(day_column_info.csv) 저장
│   ├── 02_data_quality_check.py     # 결측치/중복값 점검 + 데이터 사전(day_data_dictionary.csv) 저장
│   ├── 03_temp_cnt_scatter.py       # 온도-대여량 산점도
│   ├── 04_weathersit_cnt_boxplot.py # 날씨등급-대여량 박스플롯
│   ├── 05_season_weekday_cnt_heatmap.py  # 계절x요일 히트맵
│   ├── 06_linear_regression_cnt.py  # 선형회귀 (--include-leaky-features 옵션)
│   ├── 07_random_forest_regression_cnt.py  # 랜덤포레스트 (동일 옵션)
│   ├── 08_xgboost_regression_cnt.py # XGBoost (동일 옵션)
│   ├── 09_model_comparison_chart.py # 3개 모델 성능 비교 차트 (재학습 없음)
│   ├── 10_hyperparameter_tuning.py  # GridSearchCV 튜닝 (--model rf|xgb|both)
│   ├── 11_xgboost_feature_importance_chart.py  # 최종 모델 변수 중요도 차트 (재학습 없음)
│   ├── 12_isolation_forest_anomaly_days.py  # IsolationForest 이상치(이상한 날) 탐지
│   ├── 13_xgb_tuned_full_predict_residuals.py  # 최종 모델로 731일 전체 예측·잔차 분석
│   ├── 14_train_vs_test_performance.py  # train/test 성능 격차(과적합) 진단
│   └── 15_actual_vs_predicted_timeseries.py  # 실제값 vs 예측값 시계열 차트
├── outputs/
│   ├── quality/                     # 결측치/중복값/컬럼정보/데이터사전
│   ├── eda/                         # EDA 시각화 (png)
│   ├── model/                       # 모델 성능지표/계수/변수중요도(csv), 튜닝 파라미터(json), 차트(png),
│   │                                 # 전체 예측·잔차(xgb_tuned_full_predict_residuals.csv)
│   └── anomaly/                     # IsolationForest 이상치 목록(csv)
└── docs/
    └── CLAUDE_CODE_WORKFLOW.md      # Claude Code 활용 과정 상세 정리
```

## 재현 방법

`outputs/` 폴더는 `.gitignore` 없이 결과 파일이 그대로 커밋돼 있어, 아래 스크립트를 실행하지 않아도
저장소를 열어보는 것만으로 결과(표/차트)를 바로 확인할 수 있다. 아래 순서로 재실행하면 `outputs/`가
최신 결과로 덮어써진다 (원본 데이터 `data/day.csv`는 모든 스크립트가 읽기만 하므로 손상되지 않는다).

```bash
pip install -r requirements.txt

python scripts/01_load_data.py
python scripts/02_data_quality_check.py
python scripts/03_temp_cnt_scatter.py
python scripts/04_weathersit_cnt_boxplot.py
python scripts/05_season_weekday_cnt_heatmap.py
python scripts/06_linear_regression_cnt.py
python scripts/07_random_forest_regression_cnt.py
python scripts/08_xgboost_regression_cnt.py
python scripts/09_model_comparison_chart.py
python scripts/10_hyperparameter_tuning.py --model both
python scripts/11_xgboost_feature_importance_chart.py
python scripts/12_isolation_forest_anomaly_days.py
python scripts/13_xgb_tuned_full_predict_residuals.py
python scripts/14_train_vs_test_performance.py
python scripts/15_actual_vs_predicted_timeseries.py
```

- 실행 환경: Python 3.14
- 각 스크립트는 프로젝트 루트 기준 상대경로(`data/`, `outputs/`)를 사용하므로, 이 디렉터리 구조를 그대로
  유지한 채(스크립트를 다른 곳으로 옮기지 않고) 실행하면 된다.
- `requirements.txt`는 정확한 버전(`==`)으로 고정돼 있다. 이미 더 최신 버전의 pandas 등이 설치된
  환경이라면 `pip install -r requirements.txt` 실행 시 해당 패키지가 이 버전으로 다운그레이드된다 —
  다른 프로젝트와 환경을 공유한다면 가상환경(venv) 사용을 권장한다.
- `06`/`07`/`08`은 `--include-leaky-features` 플래그로 데이터 누수 버전(참고용)도 재현할 수 있다.
- `10`의 `GridSearchCV` 튜닝은 내부 모델(`n_jobs=1`)과 바깥 `GridSearchCV`(`n_jobs=-1`)의 병렬화 계층을
  분리해두어, 실행마다 결과가 완전히 동일하게(결정론적으로) 재현된다.
- 차트의 한글 라벨은 Windows `Malgun Gothic` 폰트를 사용한다(`plt.rcParams["font.family"]`). macOS/Linux에서
  재현하려면 각 시각화 스크립트 상단의 폰트 설정을 `AppleGothic`, `NanumGothic` 등 보유 중인 한글 폰트로
  바꿔야 한다.

## 데이터 출처

Fanaee-T, H. and Gama, J., "Event labeling combining ensemble detectors and background knowledge",
Progress in Artificial Intelligence (2013), Springer Berlin Heidelberg.
[UCI Machine Learning Repository — Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

## 라이선스

이 저장소의 코드(스크립트·문서)는 [MIT License](./LICENSE)로 배포한다. `data/day.csv`(UCI Bike
Sharing Dataset)는 별도의 [UCI 데이터셋 라이선스](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)를
따르며, 이 저장소의 MIT 라이선스 대상에 포함되지 않는다.
