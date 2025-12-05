"""
삼성전자 주가 예측 모델 구축
"""

import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from datetime import datetime

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# 디렉토리 설정
DATA_DIR = 'data'
MODEL_DIR = 'models'
VIS_DIR = 'visualizations'
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

print("=" * 80)
print("삼성전자 주가 예측 모델 구축")
print("=" * 80)

# 데이터 로드
print("\n📊 데이터 로드 중...")
df = pd.read_csv(f'{DATA_DIR}/merged_data.csv', index_col=0, parse_dates=True)
df = df.sort_index()
print(f"✅ 데이터 로드 완료: {len(df)}개 행, {len(df.columns)}개 변수")

# 목표 변수
target = 'Samsung_Price'

# 1. 특징 공학
print("\n" + "=" * 80)
print("1. 특징 공학 (Feature Engineering)")
print("=" * 80)

df_features = df.copy()

# 시차 변수
print("\n📈 시차 변수 생성 중...")
lag_periods = [1, 2, 3, 5, 7, 10, 14, 21, 30]
key_features = ['Samsung_Price', 'KOSPI', 'SK_Hynix', 'NVIDIA', 'Apple',
                'KRW_USD', 'SOXX', 'SMH', 'NASDAQ']

for feature in key_features:
    if feature in df_features.columns:
        for lag in lag_periods:
            df_features[f'{feature}_lag{lag}'] = df_features[feature].shift(
                lag)

print(f"✅ 시차 변수 생성 완료")

# 이동평균
print("\n📈 이동평균 생성 중...")
ma_periods = [7, 14, 30, 60, 90]
for feature in key_features:
    if feature in df_features.columns:
        for period in ma_periods:
            df_features[f'{feature}_ma{period}'] = df_features[feature].rolling(
                window=period).mean()

print(f"✅ 이동평균 생성 완료")

# 변화율
print("\n📈 변화율 생성 중...")
for feature in key_features:
    if feature in df_features.columns:
        df_features[f'{feature}_return'] = df_features[feature].pct_change()
        df_features[f'{feature}_return7'] = df_features[feature].pct_change(
            periods=7)
        df_features[f'{feature}_return30'] = df_features[feature].pct_change(
            periods=30)

print(f"✅ 변화율 생성 완료")

# 변동성
print("\n📈 변동성 지표 생성 중...")
for feature in key_features:
    if feature in df_features.columns:
        df_features[f'{feature}_vol7'] = df_features[feature].rolling(
            window=7).std()
        df_features[f'{feature}_vol30'] = df_features[feature].rolling(
            window=30).std()

print(f"✅ 변동성 지표 생성 완료")

# 상대적 지표
print("\n📈 상대적 지표 생성 중...")
relative_features = ['KOSPI', 'SK_Hynix',
                     'NVIDIA', 'Apple', 'SOXX', 'SMH', 'NASDAQ']
for feature in relative_features:
    if feature in df_features.columns and target in df_features.columns:
        df_features[f'{target}_to_{feature}'] = df_features[target] / \
            df_features[feature]

print(f"✅ 상대적 지표 생성 완료")

# 결측치 처리
print("\n🔧 결측치 처리 중...")
initial_rows = len(df_features)
df_features = df_features.dropna()
final_rows = len(df_features)
print(f"✅ 결측치 제거 완료: {initial_rows} → {final_rows}개 행")

df_features = df_features.replace([np.inf, -np.inf], np.nan)
df_features = df_features.dropna()

print(f"\n📊 최종 특징 수: {len(df_features.columns)}개 변수")

# 2. 데이터 준비
print("\n" + "=" * 80)
print("2. 데이터 준비")
print("=" * 80)

X = df_features.drop(columns=[target])
y = df_features[target]

print(f"\n📊 특징 수: {len(X.columns)}개")
print(f"📊 샘플 수: {len(X)}개")

# 시계열 데이터이므로 시간 순서대로 분할 (80% 학습, 20% 테스트)
split_idx = int(len(X) * 0.8)
X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]
y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

print(f"\n✅ 데이터 분할 완료:")
print(f"  - 학습 데이터: {len(X_train)}개 ({len(X_train)/len(X)*100:.1f}%)")
print(f"  - 테스트 데이터: {len(X_test)}개 ({len(X_test)/len(X)*100:.1f}%)")

# 3. 모델 학습
print("\n" + "=" * 80)
print("3. 모델 학습")
print("=" * 80)

models = {}
results = {}

# Random Forest
print("\n🌲 Random Forest 모델 학습 중...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
models['RandomForest'] = rf_model

y_train_pred_rf = rf_model.predict(X_train)
y_test_pred_rf = rf_model.predict(X_test)

train_r2_rf = r2_score(y_train, y_train_pred_rf)
test_r2_rf = r2_score(y_test, y_test_pred_rf)
train_rmse_rf = np.sqrt(mean_squared_error(y_train, y_train_pred_rf))
test_rmse_rf = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))
train_mae_rf = mean_absolute_error(y_train, y_train_pred_rf)
test_mae_rf = mean_absolute_error(y_test, y_test_pred_rf)

results['RandomForest'] = {
    'train_r2': train_r2_rf,
    'test_r2': test_r2_rf,
    'train_rmse': train_rmse_rf,
    'test_rmse': test_rmse_rf,
    'train_mae': train_mae_rf,
    'test_mae': test_mae_rf
}

print(f"✅ 학습 완료")
print(f"  학습 R²: {train_r2_rf:.4f}")
print(f"  테스트 R²: {test_r2_rf:.4f}")
print(f"  테스트 RMSE: {test_rmse_rf:.2f}원")
print(f"  테스트 MAE: {test_mae_rf:.2f}원")

# XGBoost
print("\n🚀 XGBoost 모델 학습 중...")
xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(X_train, y_train)
models['XGBoost'] = xgb_model

y_train_pred_xgb = xgb_model.predict(X_train)
y_test_pred_xgb = xgb_model.predict(X_test)

train_r2_xgb = r2_score(y_train, y_train_pred_xgb)
test_r2_xgb = r2_score(y_test, y_test_pred_xgb)
train_rmse_xgb = np.sqrt(mean_squared_error(y_train, y_train_pred_xgb))
test_rmse_xgb = np.sqrt(mean_squared_error(y_test, y_test_pred_xgb))
train_mae_xgb = mean_absolute_error(y_train, y_train_pred_xgb)
test_mae_xgb = mean_absolute_error(y_test, y_test_pred_xgb)

results['XGBoost'] = {
    'train_r2': train_r2_xgb,
    'test_r2': test_r2_xgb,
    'train_rmse': train_rmse_xgb,
    'test_rmse': test_rmse_xgb,
    'train_mae': train_mae_xgb,
    'test_mae': test_mae_xgb
}

print(f"✅ 학습 완료")
print(f"  학습 R²: {train_r2_xgb:.4f}")
print(f"  테스트 R²: {test_r2_xgb:.4f}")
print(f"  테스트 RMSE: {test_rmse_xgb:.2f}원")
print(f"  테스트 MAE: {test_mae_xgb:.2f}원")

# 앙상블
print("\n🎯 앙상블 모델 (평균)...")
y_train_pred_ensemble = (y_train_pred_rf + y_train_pred_xgb) / 2
y_test_pred_ensemble = (y_test_pred_rf + y_test_pred_xgb) / 2

train_r2_ensemble = r2_score(y_train, y_train_pred_ensemble)
test_r2_ensemble = r2_score(y_test, y_test_pred_ensemble)
train_rmse_ensemble = np.sqrt(
    mean_squared_error(y_train, y_train_pred_ensemble))
test_rmse_ensemble = np.sqrt(mean_squared_error(y_test, y_test_pred_ensemble))
train_mae_ensemble = mean_absolute_error(y_train, y_train_pred_ensemble)
test_mae_ensemble = mean_absolute_error(y_test, y_test_pred_ensemble)

results['Ensemble'] = {
    'train_r2': train_r2_ensemble,
    'test_r2': test_r2_ensemble,
    'train_rmse': train_rmse_ensemble,
    'test_rmse': test_rmse_ensemble,
    'train_mae': train_mae_ensemble,
    'test_mae': test_mae_ensemble
}

print(f"✅ 앙상블 완료")
print(f"  테스트 R²: {test_r2_ensemble:.4f}")
print(f"  테스트 RMSE: {test_rmse_ensemble:.2f}원")
print(f"  테스트 MAE: {test_mae_ensemble:.2f}원")

# 4. 모델 비교
print("\n" + "=" * 80)
print("4. 모델 비교")
print("=" * 80)

comparison_df = pd.DataFrame(results).T
print("\n📊 모델 성능 비교:")
print(comparison_df.round(4))

best_model_name = comparison_df['test_r2'].idxmax()
best_model = models[best_model_name]
print(
    f"\n🏆 최고 모델: {best_model_name} (테스트 R²: {comparison_df.loc[best_model_name, 'test_r2']:.4f})")

# 5. 특징 중요도
print("\n" + "=" * 80)
print("5. 특징 중요도 분석")
print("=" * 80)

feature_importance_rf = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n📊 Random Forest 상위 20개 중요 특징:")
print(feature_importance_rf.head(20).to_string(index=False))

# 특징 중요도 시각화
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

top_features_rf = feature_importance_rf.head(20)
axes[0].barh(range(len(top_features_rf)),
             top_features_rf['importance'], color='#1f77b4')
axes[0].set_yticks(range(len(top_features_rf)))
axes[0].set_yticklabels(top_features_rf['feature'], fontsize=9)
axes[0].set_xlabel('중요도', fontsize=12)
axes[0].set_title('Random Forest - 상위 20개 특징 중요도', fontsize=14, pad=15)
axes[0].invert_yaxis()
axes[0].grid(True, alpha=0.3, axis='x')

feature_importance_xgb = pd.DataFrame({
    'feature': X.columns,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

top_features_xgb = feature_importance_xgb.head(20)
axes[1].barh(range(len(top_features_xgb)),
             top_features_xgb['importance'], color='#ff7f0e')
axes[1].set_yticks(range(len(top_features_xgb)))
axes[1].set_yticklabels(top_features_xgb['feature'], fontsize=9)
axes[1].set_xlabel('중요도', fontsize=12)
axes[1].set_title('XGBoost - 상위 20개 특징 중요도', fontsize=14, pad=15)
axes[1].invert_yaxis()
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(f'{VIS_DIR}/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 저장 완료: {VIS_DIR}/feature_importance.png")

# 6. 예측 결과 시각화
print("\n" + "=" * 80)
print("6. 예측 결과 시각화")
print("=" * 80)

test_dates = y_test.index

fig, axes = plt.subplots(3, 1, figsize=(16, 16))

axes[0].plot(test_dates, y_test.values, label='실제 주가',
             linewidth=2, color='#1f77b4')
axes[0].plot(test_dates, y_test_pred_rf, label='예측 주가 (RF)',
             linewidth=2, color='#ff7f0e', alpha=0.8)
axes[0].set_xlabel('날짜', fontsize=12)
axes[0].set_ylabel('주가 (원)', fontsize=12)
axes[0].set_title(
    f'Random Forest 예측 결과 (테스트 기간)\nR² = {test_r2_rf:.4f}, RMSE = {test_rmse_rf:.2f}원', fontsize=14, pad=15)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

axes[1].plot(test_dates, y_test.values, label='실제 주가',
             linewidth=2, color='#1f77b4')
axes[1].plot(test_dates, y_test_pred_xgb, label='예측 주가 (XGB)',
             linewidth=2, color='#2ca02c', alpha=0.8)
axes[1].set_xlabel('날짜', fontsize=12)
axes[1].set_ylabel('주가 (원)', fontsize=12)
axes[1].set_title(
    f'XGBoost 예측 결과 (테스트 기간)\nR² = {test_r2_xgb:.4f}, RMSE = {test_rmse_xgb:.2f}원', fontsize=14, pad=15)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

axes[2].plot(test_dates, y_test.values, label='실제 주가',
             linewidth=2, color='#1f77b4')
axes[2].plot(test_dates, y_test_pred_ensemble, label='예측 주가 (앙상블)',
             linewidth=2, color='#d62728', alpha=0.8)
axes[2].set_xlabel('날짜', fontsize=12)
axes[2].set_ylabel('주가 (원)', fontsize=12)
axes[2].set_title(
    f'앙상블 예측 결과 (테스트 기간)\nR² = {test_r2_ensemble:.4f}, RMSE = {test_rmse_ensemble:.2f}원', fontsize=14, pad=15)
axes[2].legend(fontsize=11)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{VIS_DIR}/prediction_results.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 저장 완료: {VIS_DIR}/prediction_results.png")

# 예측 vs 실제 산점도
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

axes[0].scatter(y_test.values, y_test_pred_rf, alpha=0.5, s=10)
axes[0].plot([y_test.min(), y_test.max()], [
             y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[0].set_xlabel('실제 주가 (원)', fontsize=12)
axes[0].set_ylabel('예측 주가 (원)', fontsize=12)
axes[0].set_title(
    f'Random Forest: 예측 vs 실제\nR² = {test_r2_rf:.4f}', fontsize=14, pad=15)
axes[0].grid(True, alpha=0.3)

axes[1].scatter(y_test.values, y_test_pred_xgb, alpha=0.5, s=10)
axes[1].plot([y_test.min(), y_test.max()], [
             y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[1].set_xlabel('실제 주가 (원)', fontsize=12)
axes[1].set_ylabel('예측 주가 (원)', fontsize=12)
axes[1].set_title(
    f'XGBoost: 예측 vs 실제\nR² = {test_r2_xgb:.4f}', fontsize=14, pad=15)
axes[1].grid(True, alpha=0.3)

axes[2].scatter(y_test.values, y_test_pred_ensemble, alpha=0.5, s=10)
axes[2].plot([y_test.min(), y_test.max()], [
             y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[2].set_xlabel('실제 주가 (원)', fontsize=12)
axes[2].set_ylabel('예측 주가 (원)', fontsize=12)
axes[2].set_title(
    f'앙상블: 예측 vs 실제\nR² = {test_r2_ensemble:.4f}', fontsize=14, pad=15)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{VIS_DIR}/prediction_scatter.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 저장 완료: {VIS_DIR}/prediction_scatter.png")

# 7. 모델 저장
print("\n" + "=" * 80)
print("7. 모델 저장")
print("=" * 80)

joblib.dump(rf_model, f'{MODEL_DIR}/random_forest_model.pkl')
joblib.dump(xgb_model, f'{MODEL_DIR}/xgboost_model.pkl')
joblib.dump(best_model, f'{MODEL_DIR}/best_model.pkl')
joblib.dump(list(X.columns), f'{MODEL_DIR}/feature_names.pkl')

print(f"✅ 모델 저장 완료")

# 결과 요약 저장
summary = {
    '모델_성능': comparison_df.to_dict(),
    '최고_모델': best_model_name,
    '특징_수': len(X.columns),
    '학습_샘플_수': len(X_train),
    '테스트_샘플_수': len(X_test),
    '생성_일시': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}

with open(f'{MODEL_DIR}/model_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

print(f"✅ 요약 저장 완료: {MODEL_DIR}/model_summary.json")

print("\n" + "=" * 80)
print("✅ 모델 구축 완료!")
print("=" * 80)
