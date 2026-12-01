# 학회 발표와 시각화 결과

[학회 발표자료 PDF · 13쪽](conference-slides.pdf)에는 연구 질문, 표본 구성, 모델 성능, 주증상 결합 실험, SHAP 분석과 한계가 담겨 있다.

아래 PNG 49개는 연구 노트북에 저장된 그림을 그대로 추출한 것이다. 더 높은 해상도가 필요하면 노트북을 실행해 `NEDIS_results/`에 저장되는 600 dpi PNG를 사용한다.

## 표본과 모델 성능

| 그림 | 읽는 방법 |
|---|---|
| [01 · 센터 종별 및 이송수단별 건수](figures/01_cohort.png) | 왼쪽은 두 센터의 표본 수, 오른쪽은 각 이송수단의 센터별 구성이다. |
| [02 · 발병 후 내원까지의 경과시간](figures/02_interval.png) | 센터별 분포와 긴 꼬리를 비교한다. 가로축은 10분까지 선형이고 이후 로그 형태로 표시된다. |
| [03 · 발병 시간대](figures/03_regional_share.png) | 각 시간대에 속한 내원 기록 중 권역센터에 도착한 비율이다. |
| [04 · 손상기전](figures/04_regional_share.png) | 빈도가 높은 손상기전 10개에서 각 기전 내 권역센터 도착 비율을 비교한다. |
| [05 · 의도성](figures/05_regional_share.png) | 의도성 범주별 권역센터 도착 비율을 비교한다. |
| [06 · 스피어만 상관계수](figures/06_correlation.png) | 6개 수치형 입력 사이의 순위 상관을 표시한다. |
| [07 · 여섯 모델의 혼동행렬](figures/07_confusion_matrices.png) | 행은 실제 도착 기관, 열은 예측 기관이다. 각 칸의 백분율은 같은 행의 실제 도착 건수를 분모로 한다. |

## 모델별 SHAP 그림

각 행의 첫 링크는 해당 모델의 그림 7개를 모은 폴더다. 벌떼그림에서 양의 값은 권역센터 예측 확률을 높인 기여, 음의 값은 낮춘 기여다. 중요도 막대는 사례별 기여도의 절댓값을 평균한 값이다.

| 모델 | 사례별 기여 방향 | 평균 절대 기여도 |
|---|---|---|
| [LightGBM](figures/lightgbm/) | [벌떼그림](figures/lightgbm/08_shap_beeswarm_lightgbm.png) | [변수 중요도](figures/lightgbm/09_shap_importance_lightgbm.png) |
| [CatBoost](figures/catboost/) | [벌떼그림](figures/catboost/08_shap_beeswarm_catboost.png) | [변수 중요도](figures/catboost/09_shap_importance_catboost.png) |
| [XGBoost](figures/xgboost/) | [벌떼그림](figures/xgboost/08_shap_beeswarm_xgboost.png) | [변수 중요도](figures/xgboost/09_shap_importance_xgboost.png) |
| [Logistic GAM](figures/logistic_gam/) | [벌떼그림](figures/logistic_gam/08_shap_beeswarm_logistic_gam.png) | [변수 중요도](figures/logistic_gam/09_shap_importance_logistic_gam.png) |
| [로지스틱 회귀](figures/logistic_regression/) | [벌떼그림](figures/logistic_regression/08_shap_beeswarm_logistic_regression.png) | [변수 중요도](figures/logistic_regression/09_shap_importance_logistic_regression.png) |
| [랜덤 포레스트](figures/random_forest/) | [벌떼그림](figures/random_forest/08_shap_beeswarm_random_forest.png) | [변수 중요도](figures/random_forest/09_shap_importance_random_forest.png) |

각 폴더의 10–14번 그림은 순서대로 **DUR, 발병 시간대, 주증상 표준코드, 손상기전, 연령군**과 해당 변수의 기여도 사이의 관계를 보여 준다.

## 수치표

| 파일 | 내용 |
|---|---|
| [교차검증 성능](tables/cv_summary.csv) | 주증상 입력 조건 3종 × 모델 6종. 5개 폴드에서 얻은 각 지표의 평균과 표준편차 |
| [시험 세트 성능](tables/test_metrics.csv) | 두 주증상 열을 결합한 모델별 정확도·정밀도·재현율·F1·ROC-AUC·PR-AUC |
| [변수별 평균 절대 SHAP 기여도](tables/shap_importance.csv) | 시험 사례 800건에서 추정한 입력변수 17개 × 모델 6종의 기여도 |

수치표는 원본 노트북에 저장된 출력의 표시 자릿수를 따른다. PR-AUC는 정밀도–재현율 곡선을 사다리꼴 방식으로 적분한 값이다. [연구 방법과 주요 결과](../README.md)
