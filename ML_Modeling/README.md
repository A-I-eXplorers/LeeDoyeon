# Titanic 머신러닝 모델 : Ridge / Lasso / Elastic Net

| 주차 | 모델 | 코드 |
| --- | --- | --- |
| 1주차 | Ridge | [01.Ridge.ipynb](01.Ridge.ipynb) |
| 2주차 | Lasso | [02.Lasso.ipynb](02.Lasso.ipynb) |
| 3주차 | Elastic Net | - |

## 1주차 : Ridge

### 개념
- 선형모델의 오차 제곱합에 **가중치 제곱합(L2)** 벌점을 더해서 최소화
- `min ||y - Xw||² + α||w||²`  =>  `w = (XᵀX + αI)⁻¹Xᵀy`
- `α` 클수록 가중치가 0에 가까워짐 (완전히 0은 X)
- 장점: 과적합 억제, 상관 높은 변수가 있어도 가중치 안정적
- 단점: 변수 선택 X, 스케일링 필수, 상호작용은 스스로 못 잡음
- 분류(`RidgeClassifier`): 라벨 -1/+1 로 회귀 후 부호로 판단

### 구현 과정
1. `fetch_openml('titanic')` 1309명, 누수 컬럼(`boat`, `body`) 제거
2. `test_size=0.2, stratify=y, random_state=42` 로 **먼저 분할**
3. 결측치 대체값은 train 기준, 파생 변수 + 원-핫 인코딩 (feature 13개), StandardScaler
4. numpy 로 직접 푼 가중치 == sklearn 결과 확인
5. 5-fold CV 로 alpha 탐색 (동점이면 큰 값) => `alpha = 2.68`

### 특성 선택
- 제거: `boat`, `body` (누수), `name`, `ticket`, `home.dest`, `cabin`
- 파생 변수로 대체: `age` → `age_group`, `fare` → `fare_log`, `sibsp`/`parch` → `family_type`, `deck` → `has_deck`
- 사용: `pclass`, `sex`, `has_deck`, `age_missing`, `fare_log`, `embarked`, `family_type`, `age_group` (인코딩 후 13개)

### 성능 (test 262명)

| 모델 | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| baseline (전부 사망) | 0.618 | 0.000 | 0.000 | 0.000 |
| **Ridge (α=2.68)** | **0.828** | **0.778** | **0.770** | **0.774** |
| Ridge (α=1000) | 0.779 | 0.750 | 0.630 | 0.685 |

- ROC-AUC 0.860 / train accuracy 0.799

### 분석
- 성별(여성)이 생존 방향으로 가장 큼. 대가족, 낮은 객실 등급, (어린이 대비) 성인 연령대는 사망 방향
- α 0.001 ~ 2.7 은 CV 점수가 같음 => data(1047) 대비 feature(13)가 적어 과적합이 작은 듯
- α 가 약 1000 이상이면 과소적합
- Lasso(2주차)에서 가중치가 0이 되는 변수 선택 효과를 비교해봄

## 2주차 : Lasso

### 개념
- 선형모델의 오차 제곱합에 **가중치 절댓값 합(L1)** 벌점을 더해서 최소화
- `min 1/(2n)·||y - Xw||² + α||w||₁`
- `α` 클수록 가중치가 **정확히 0** 이 됨 => 변수 선택 (Ridge 와 차이)
- 절댓값은 미분이 안 돼서 정답식이 없음 => coordinate descent (변수 하나씩 업데이트)
- 장점: 변수 선택, 해석 쉬움 / 단점: 상관 높은 변수 중 하나만 남기는 경향, 스케일링 필수
- `LassoClassifier` 는 없음 => Ridge 때처럼 라벨 -1/+1 로 `Lasso` 회귀 후 부호로 판단

### 구현 과정
1. 데이터, 분할(`0.2 / stratify / 42`), 전처리는 Ridge 와 동일
2. 직접 짠 coordinate descent == sklearn `Lasso` 확인 (최대 차이 4e-11)
3. 5-fold CV 로 alpha 탐색 (동점이면 큰 값) => `alpha = 0.00244`
4. 1-SE 규칙(최고 점수와 표준오차 1개 이내 중 가장 센 규제)도 같이 봄 => `alpha = 0.0494`

### 성능 (test 262명)

| 모델 | feature | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| baseline (전부 사망) | - | 0.618 | 0.000 | 0.000 | 0.000 |
| Ridge (α=2.68) | 13 | 0.828 | 0.778 | 0.770 | 0.774 |
| **Lasso (α=0.00244)** | 13 | **0.832** | **0.792** | **0.760** | **0.776** |
| Lasso 1-SE (α=0.0494) | 8 | 0.828 | 0.816 | 0.710 | 0.759 |
| Logistic L1 (C=1) | - | 0.828 | 0.772 | 0.780 | 0.776 |

- Lasso (best α): ROC-AUC 0.860 / train accuracy 0.794 / Confusion Matrix [[142, 20], [24, 76]]

### 분석
- best α 는 규제가 거의 없는 구간이라 13개가 다 남음 => Ridge 와 거의 같은 결과 (1명 차이라 우열을 가리기 어려움)
- 1-SE α 에선 8개만 써도 accuracy 동일. 나이 구간(청소년/청년/노년), `age_missing`, `embarked_Q` 가 0 이 됨
- 대신 Recall 은 0.76 => 0.71 로 떨어지고 Precision 은 오름
- Ridge 는 비슷한 변수끼리 가중치를 나눠 갖고, Lasso 는 일부만 남기는 것으로 보임
- 다음 주 Elastic Net 으로 L1 + L2 같이 써보기
