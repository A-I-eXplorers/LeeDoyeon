# Titanic 머신러닝 모델 : Ridge / Lasso / Elastic Net

| 주차 | 모델 | 코드 |
| --- | --- | --- |
| 1주차 | Ridge | [01.Ridge.ipynb](01.Ridge.ipynb) |
| 2주차 | Lasso | - |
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
- 다음 주 Lasso 는 가중치가 0이 되는 변수 선택 효과를 비교해보기
