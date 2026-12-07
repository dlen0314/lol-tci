# 4대 라인 TCI 지도학습 보고서

이 실험은 TOP·MIDDLE·JUNGLE·BOTTOM마다 경기 초반 행동으로 **종료 시점의 라인 우위**를 예측하는 회귀 모델을 학습한다. BOTTOM은 ADC와 UTILITY 두 명을 합친 듀오다. 점수가 높을수록 상대 라인 대비 우위가 클 것으로 예측했다는 뜻이며, 인과적 기여도나 독립적인 개인 실력 점수는 아니다.

## 1. 데이터 및 분할

- 매치·타임라인 1,076/1,076개 파일 쌍에서 `matchId`가 같은 기록을 연결했다. 중복 제거 뒤 37,464경기를 사용했다. 입력은 `queueId=420`, 각 진영의 다섯 역할 확인, 20분 시점 가용 여부를 기준으로 필터링했다.
- 전체 처리 요약: `{"different_queue": 641, "duplicate_matches": 0, "match_without_timeline": 0, "used": 37464}`. 파일 간 중복 제외: 0건.
- 모든 라인에서 블루 합계 − 레드 합계를 계산했다. 20분 정각에 가장 가까운 프레임을 1초 허용 범위에서 선택했다. 실제 스냅샷은 1200.154–1200.590초이며, 이벤트도 해당 스냅샷까지 집계했다.
- 경기 시작 시간 순으로 분할하고, 같은 시각의 경기는 나누지 않았다. 테스트 경기는 후보 선정에 사용하지 않았다.

| Split | Matches | First | Last |
|---|---:|---|---|
| train | 26,224 | 2025-01-08 00:08 UTC | 2025-03-02 15:43 UTC |
| validation | 5,620 | 2025-03-02 15:48 UTC | 2025-03-17 16:54 UTC |
| test | 5,620 | 2025-03-17 16:55 UTC | 2025-04-09 20:58 UTC |

## 2. 타깃 선정

종료 시점의 골드, 챔피언 피해량, 경험치 격차와 두 합성 후보를 비교했다. 합성 후보는 학습 세트의 양 진영 관점(±격차)으로 표준편차를 계산하여 나눈 뒤 동등 가중치로 합산했다. 단위 차이를 줄이지만 개별 지표 정보가 보존되는 것은 아니다. 각 후보 한 개를 넣은 동일한 로지스틱 회귀로 검증 승패 정확도를 비교했다. 동률이면 단일 지표를 우선했다. 이는 종료 지표와 승패의 연관성 평가이며, 경기 중 승패 예측 정확도가 아니다.

| Lane | Majority | Gold | Damage | XP | Gold+Damage | Gold+XP | Selected | Test (selected / majority) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| TOP | 52.17% | 72.63% | 62.99% | 83.40% | 69.23% | 79.32% | xp | 83.90% / 53.49% |
| MIDDLE | 52.17% | 76.42% | 65.66% | 85.44% | 73.77% | 82.79% | xp | 84.11% / 53.49% |
| JUNGLE | 52.17% | 80.91% | 68.88% | 89.63% | 76.57% | 87.28% | xp | 89.70% / 53.49% |
| BOTTOM | 52.17% | 84.77% | 69.84% | 94.47% | 79.13% | 92.15% | xp | 94.00% / 53.49% |

## 3. 피처 정의와 근거

입력은 모두 상대 대비 누적 격차다. 타깃 후보의 골드·챔피언 피해량·경험치와 그 파생 통계(레벨 등)는 모든 모델의 입력에서 제외했다. 경제와 교전 피처의 상관관계는 허용하지만 타깃 자체는 재사용하지 않았다. 아래 사유는 도메인 가설이며 인과관계의 증거가 아니다.

| Lane | Features | Domain rationale |
|---|---|---|
| TOP | cs, solo, plates, kills, deaths, assists | Lane CS measures farming; solo kills and turret plate last hits capture individual combat and structure pressure. A plate last hit is not credit for everyone who contributed. |
| MIDDLE | cs, solo, other_role_takedowns, kills, deaths, assists | Lane CS and solo kills measure farming and direct combat. Takedowns involving victims assigned another role measure cross-role interaction, not the location of a roam. |
| JUNGLE | jungle_cs, elite_kills, elite_assists, kills, deaths, assists | Jungle CS measures camp farming; epic-monster last hits and recorded assists measure objective involvement, not uncontested objective control. |
| BOTTOM | cs, wards_placed, wards_cleared, kills, deaths, assists | The ADC and support are summed. CS measures duo farm; wards placed and cleared capture active vision work more directly than kills alone. |

## 4. 회귀 모델과 성능

검증 MAE로 모델을 선정하고 학습+검증에 재학습한 뒤 최신 테스트 경기에서 선정 모델과 평균 기준선을 비교했다. 학습 시 진영을 뒤집은 (−X, −y)도 포함했고, 예측을 (f(X)−f(−X))/2로 정의해 진영을 바꾸면 부호만 바뀌게 했다. 피처 스케일링은 학습 데이터에서만 적합했다. MAE/RMSE의 단위는 라인별 선택 타깃에 따라 다르므로 라인 간 수치를 직접 비교하지 않는다.

| Lane | Stage | Model | MAE | RMSE | R² |
|---|---|---|---:|---:|---:|
| TOP | validation | Mean | 2474.725 | 2988.608 | -0.000 |
| TOP | validation | Linear | 1930.450 | 2391.532 | 0.359 |
| TOP | validation | Ridge | 1930.459 | 2391.533 | 0.359 |
| TOP | validation | RandomForest | 1944.794 | 2413.834 | 0.347 |
| TOP | validation | HistGradientBoosting | 1936.041 | 2400.769 | 0.354 |
| TOP | test | Linear | 1945.443 | 2403.396 | 0.374 |
| TOP | test | Mean | 2516.024 | 3038.049 | -0.001 |
| MIDDLE | validation | Mean | 2461.666 | 2941.922 | -0.000 |
| MIDDLE | validation | Linear | 1903.815 | 2371.071 | 0.350 |
| MIDDLE | validation | Ridge | 1903.839 | 2371.071 | 0.350 |
| MIDDLE | validation | RandomForest | 1907.517 | 2380.718 | 0.345 |
| MIDDLE | validation | HistGradientBoosting | 1898.688 | 2370.526 | 0.351 |
| MIDDLE | test | HistGradientBoosting | 1908.189 | 2395.236 | 0.330 |
| MIDDLE | test | Mean | 2418.340 | 2926.378 | -0.000 |
| JUNGLE | validation | Mean | 3064.480 | 3601.266 | -0.000 |
| JUNGLE | validation | Linear | 2127.288 | 2666.020 | 0.452 |
| JUNGLE | validation | Ridge | 2127.291 | 2666.023 | 0.452 |
| JUNGLE | validation | RandomForest | 2110.989 | 2675.404 | 0.448 |
| JUNGLE | validation | HistGradientBoosting | 2101.503 | 2662.175 | 0.453 |
| JUNGLE | test | HistGradientBoosting | 2098.310 | 2641.078 | 0.463 |
| JUNGLE | test | Mean | 3070.653 | 3606.980 | -0.001 |
| BOTTOM | validation | Mean | 4076.991 | 4641.060 | -0.000 |
| BOTTOM | validation | Linear | 3281.357 | 3980.612 | 0.264 |
| BOTTOM | validation | Ridge | 3281.381 | 3980.607 | 0.264 |
| BOTTOM | validation | RandomForest | 3274.806 | 4010.715 | 0.253 |
| BOTTOM | validation | HistGradientBoosting | 3255.842 | 3983.034 | 0.263 |
| BOTTOM | test | HistGradientBoosting | 3254.141 | 3961.298 | 0.279 |
| BOTTOM | test | Mean | 4104.639 | 4666.927 | -0.000 |

선정 모델과 기준선의 방법론:

- **Mean:** Predicts the training target mean, without using game features.
- **Linear:** 최소제곱법으로 잔차 제곱합을 최소화한다. 다른 입력이 같을 때 계수는 해당 피처 변화와 예측값 변화의 관계를 나타내며, 인과 효과가 아니다.
- **HistGradientBoosting:** 피처를 히스토그램 구간으로 나눠 분할을 찾고, 이전 예측의 오차를 줄이는 트리를 순차적으로 더한다. 최대 리프 15개, 리프 최소 표본 25개, 학습률 0.08, 최대 100회로 복잡도를 제한했다.

## 5. TCI 활용과 한계

테스트 경기 예측을 같은 라인의 양 진영 예측 분포에서 백분위(0–100)로 표시했다. 소환사 또는 봇 듀오별로 백분위 평균과 경기 수를 함께 계산하고, 5경기 미만은 해석을 보류하도록 표시했다. 다섯 경기 요건은 통계적 신뢰성을 보장하지 않는 최소 안내 기준이다.

| Lane | Entity | With ≥5 test games |
|---|---|---:|
| TOP | Player | 423 |
| MIDDLE | Player | 473 |
| JUNGLE | Player | 415 |
| BOTTOM | ADC–Support duo | 15 |

챔피언·매치업·패치·티어·팀원 효과를 통제하지 않았으며 동일 플레이어가 서로 다른 경기에 등장할 수 있다. 신규 소환사로의 일반화나 티어 판별력은 별도의 검증이 필요하다. 테스트 분포 백분위는 이 실험을 설명하는 값으로, 운영에서는 고정된 과거 분포를 쓰는 것이 적절하다.

## 6. 재현 방법

Python 환경에서 numpy, scipy, scikit-learn, joblib, threadpoolctl을 설치하고 프로젝트 폴더에서 실행한다.

```powershell
python tci_extract.py --minute 20
python tci_train.py --minute 20
```

입력은 루트 및 `match_data/`의 `match_N.json` / `timeline_N.json`이다. 출력은 `tci_results/`에 저장된다. GitHub에는 코드와 이 보고서만 올리고 원본 JSON, 캐시, 선수 식별자 해시가 포함된 결과는 올리지 않는다.

데이터 구조 참고: [Riot Games Match-V5 API](https://developer.riotgames.com/apis#match-v5). 피처 해석은 이 API의 기록 항목에 근거한 분석 가설이다.


## 7. 최종 관측 시점을 20분으로 변경한 근거

동일 경기와 동일 모델 설정으로 10분·15분·20분을 비교한 결과, 네 라인 모두 20분에서 종료 경험치 격차의 테스트 예측 오차가 가장 낮았다. 이에 최종 기준을 20분으로 변경하고, 20분 입력에서 검증 MAE를 기준으로 모델을 다시 선정했다. MIDDLE은 선형회귀에서 히스토그램 그래디언트 부스팅으로 변경됐다.

이 시점 선택에는 이미 관찰한 테스트 결과가 사용됐다. 따라서 아래 성능은 관측 시점까지 독립적으로 고른 새 테스트 검증이 아닌 탐색적 후속 결과다. 최종 확증에는 별도의 미사용 데이터가 필요하다. 20분은 이번 세 후보 중 종료 성과 예측 오차가 가장 낮았던 시점이며, 순수 라인전 평가에 가장 적합하거나 모든 시점 중 최적이라고 입증한 것은 아니다.

실험 기록: `TIME_COMPARISON.md`. 이전 15분 모델과 결과는 `archive_15m/`에 보관했다. 현재 `models/`와 TCI CSV는 20분 기준이다.