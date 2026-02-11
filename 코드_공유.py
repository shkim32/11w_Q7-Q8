# 라이브러리 및 데이터 불러오기

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.datasets import load_wine

from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt

wine = load_wine()

# feature로 사용할 데이터에서는 'target' 컬럼을 drop합니다.
# target은 'target' 컬럼만을 대상으로 합니다.
# X, y 데이터를 test size는 0.2, random_state 값은 42로 하여 train 데이터와 test 데이터로 분할합니다.

# 1. 와인 데이터를 데이터프레임으로 변환
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target'] = wine.target

# 2. Feature(X)와 Target(y) 분리
X = df.drop('target', axis=1)
y = df['target']

# 3. 데이터 분할 (Train/Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


####### A 작업자 작업 수행 #######
from sklearn.tree import DecisionTreeClassifier

# 1. DT 모델 생성
dt = DecisionTreeClassifier(random_state=42)

# 2. 하이퍼파라미터 그리드 설정
param_grid_dt = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2, 3, 4, 5],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# 3. GridSearch 수행 (cv=5, accuracy 기준)
grid_dt = GridSearchCV(dt, param_grid_dt, cv=5, scoring='accuracy')
grid_dt.fit(X_train, y_train)

# 4. 결과 출력
print(f"DT Best Params: {grid_dt.best_params_}")
print(f"DT Best Score: {grid_dt.best_score_}")

# 5. Feature Importance 시각화
best_dt = grid_dt.best_estimator_
plt.figure(figsize=(10, 6))
plt.barh(wine.feature_names, best_dt.feature_importances_)
plt.title("DT Feature Importance")
# plt.show() # 필요시 주석 해제

####### B 작업자 작업 수행 #######
from xgboost import XGBClassifier

# 1. 모델 생성 (조건: XGBClassifier)
xgb = XGBClassifier(random_state=42, eval_metric='logloss')

# 2. 하이퍼파라미터 후보 설정
param_grid_xgb = {
    'max_depth': [3, 5, 7, 9, 15],
    'learning_rate': [0.1, 0.01, 0.001],
    'n_estimators': [50, 100, 200, 300]
}

# 3. GridSearch 수행 (조건: cv=5, scoring='accuracy')
grid_xgb = GridSearchCV(xgb, param_grid_xgb, cv=5, scoring='accuracy')
grid_xgb.fit(X_train, y_train)

# 4. 최적 파라미터 및 점수 출력
print(f"XGB Best Params: {grid_xgb.best_params_}")
print(f"XGB Best Score: {grid_xgb.best_score_}")

# 5. Feature Importance 시각화
best_xgb = grid_xgb.best_estimator_
plt.figure(figsize=(10, 6))
plt.barh(wine.feature_names, best_xgb.feature_importances_)
plt.title("XGB Feature Importance")
plt.show()