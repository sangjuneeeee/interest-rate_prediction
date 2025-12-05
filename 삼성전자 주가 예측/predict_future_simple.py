"""
삼성전자 주가 미래 예측 (간소화 버전)
- 과거 데이터로 모델 학습
- 미래 예측
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import joblib
import os
from datetime import datetime, timedelta

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

DATA_DIR = 'data'
MODEL_DIR = 'models'
PRED_DIR = 'predictions'
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

print("=" * 80)
print("삼성전자 주가 미래 예측 (한 달 후까지)")
print("=" * 80)

# 1. 데이터 로드
print("\n📊 데이터 로드 중...")
df = pd.read_csv(f'{DATA_DIR}/merged_data.csv', index_col=0, parse_dates=True)
df = df.sort_index()
print(f"✅ 데이터 로드 완료: {len(df)}개 행")

# 2. 특징 공학
def create_features(df_input):
    """특징 공학"""
    df_features = df_input.copy()
    
    lag_periods = [1, 2, 3, 5, 7, 10, 14, 21, 30]
    key_features = ['Samsung_Price', 'KOSPI', 'SK_Hynix', 'NVIDIA', 'Apple', 
                    'KRW_USD', 'SOXX', 'SMH', 'NASDAQ']
    
    for feature in key_features:
        if feature in df_features.columns:
            for lag in lag_periods:
                df_features[f'{feature}_lag{lag}'] = df_features[feature].shift(lag)
    
    ma_periods = [7, 14, 30, 60, 90]
    for feature in key_features:
        if feature in df_features.columns:
            for period in ma_periods:
                df_features[f'{feature}_ma{period}'] = df_features[feature].rolling(window=period).mean()
    
    for feature in key_features:
        if feature in df_features.columns:
            df_features[f'{feature}_return'] = df_features[feature].pct_change()
            df_features[f'{feature}_return7'] = df_features[feature].pct_change(periods=7)
            df_features[f'{feature}_return30'] = df_features[feature].pct_change(periods=30)
    
    for feature in key_features:
        if feature in df_features.columns:
            df_features[f'{feature}_vol7'] = df_features[feature].rolling(window=7).std()
            df_features[f'{feature}_vol30'] = df_features[feature].rolling(window=30).std()
    
    relative_features = ['KOSPI', 'SK_Hynix', 'NVIDIA', 'Apple', 'SOXX', 'SMH', 'NASDAQ']
    for feature in relative_features:
        if feature in df_features.columns and 'Samsung_Price' in df_features.columns:
            df_features[f'Samsung_Price_to_{feature}'] = df_features['Samsung_Price'] / df_features[feature]
    
    df_features = df_features.replace([np.inf, -np.inf], np.nan)
    return df_features

print("\n🔧 특징 공학 중...")
df_features = create_features(df)
df_features = df_features.dropna()

target = 'Samsung_Price'
feature_cols = [col for col in df_features.columns if col != target]
X = df_features[feature_cols]
y = df_features[target]

print(f"✅ 특징 공학 완료: {len(X.columns)}개 특징, {len(X)}개 샘플")

# 3. 모델 학습 (전체 데이터 사용)
print("\n🌲 모델 학습 중...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X, y)

xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(X, y)

print("✅ 모델 학습 완료")

# 모델 저장
joblib.dump(rf_model, f'{MODEL_DIR}/rf_model.pkl')
joblib.dump(xgb_model, f'{MODEL_DIR}/xgb_model.pkl')
joblib.dump(list(X.columns), f'{MODEL_DIR}/feature_names.pkl')
print("✅ 모델 저장 완료")

# 4. 미래 예측 (한 달 후까지, 약 22 영업일)
print("\n🔮 미래 예측 중...")
latest_date = df.index.max()
prediction_dates = pd.bdate_range(start=latest_date + timedelta(days=1), periods=22, freq='B')
print(f"  예측 기간: {prediction_dates[0].strftime('%Y-%m-%d')} ~ {prediction_dates[-1].strftime('%Y-%m-%d')} (약 1개월)")

current_data = df.copy()
predictions = []

for pred_date in prediction_dates:
    # 특징 준비
    current_features = create_features(current_data)
    current_features = current_features.dropna()
    
    if len(current_features) == 0:
        break
    
    latest_row = current_features.iloc[-1:][feature_cols].copy()
    
    # 결측치 처리
    for col in latest_row.columns:
        if pd.isna(latest_row[col].iloc[0]):
            if col in current_features.columns:
                latest_row[col] = current_features[col].iloc[-1]
            else:
                latest_row[col] = 0
    
    # 예측
    try:
        rf_pred = rf_model.predict(latest_row)[0]
        xgb_pred = xgb_model.predict(latest_row)[0]
        ensemble_pred = (rf_pred + xgb_pred) / 2
        
        predictions.append({
            'Date': pred_date,
            'RF_Prediction': rf_pred,
            'XGB_Prediction': xgb_pred,
            'Ensemble_Prediction': ensemble_pred
        })
        
        # 데이터 업데이트
        new_row = current_data.iloc[-1:].copy()
        new_row.index = [pred_date]
        new_row['Samsung_Price'] = ensemble_pred
        
        for col in ['KOSPI', 'SK_Hynix', 'NVIDIA', 'Apple', 'SOXX', 'SMH', 'NASDAQ', 'KRW_USD']:
            if col in new_row.columns:
                if len(current_data) >= 10:
                    recent_trend = current_data[col].tail(10).pct_change().mean()
                    if not pd.isna(recent_trend) and abs(recent_trend) < 0.1:
                        new_row[col] = current_data[col].iloc[-1] * (1 + recent_trend)
                    else:
                        new_row[col] = current_data[col].iloc[-1]
                else:
                    new_row[col] = current_data[col].iloc[-1]
        
        current_data = pd.concat([current_data, new_row])
        current_data = current_data.sort_index()
        
        # 특징 재계산
        current_data = create_features(current_data)
        
    except Exception as e:
        break

predictions_df = pd.DataFrame(predictions)
predictions_df.set_index('Date', inplace=True)

print(f"✅ 예측 완료: {len(predictions_df)}개 날짜")

# 5. 결과 저장 및 시각화
predictions_df.to_csv(f'{PRED_DIR}/future_predictions.csv')

# 시각화
fig, ax = plt.subplots(figsize=(18, 10))

past_data = df['Samsung_Price'].tail(90)
ax.plot(past_data.index, past_data.values, label='과거 주가 (최근 90일)', linewidth=2.5, color='#1f77b4', marker='o', markersize=2)
ax.plot(predictions_df.index, predictions_df['Ensemble_Prediction'], 
        label='예측 주가 (앙상블)', linewidth=2.5, color='#ff7f0e', marker='s', markersize=3)

latest_date = past_data.index.max()
ax.axvline(x=latest_date, color='red', linestyle='--', linewidth=2.5, alpha=0.8, label='현재 시점')

current_price = past_data.iloc[-1]
pred_end_price = predictions_df['Ensemble_Prediction'].iloc[-1]
change_pct = ((pred_end_price - current_price) / current_price) * 100

ax.scatter([latest_date], [current_price], color='red', s=300, zorder=5, marker='*', edgecolors='black', linewidth=2)
ax.scatter([predictions_df.index[-1]], [pred_end_price], color='green', s=200, zorder=5, marker='s', edgecolors='black', linewidth=2)

info_text = f'현재: {current_price:.0f}원\n1달 후 예측: {pred_end_price:.0f}원\n예상 변화율: {change_pct:+.2f}%'
ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=12, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

ax.set_xlabel('날짜', fontsize=14, fontweight='bold')
ax.set_ylabel('주가 (원)', fontsize=14, fontweight='bold')
ax.set_title('삼성전자 주가 미래 예측 (한 달 후까지)', fontsize=17, pad=20, fontweight='bold')
ax.legend(fontsize=11, loc='best', framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{PRED_DIR}/future_predictions.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✅ 결과 저장:")
print(f"  - {PRED_DIR}/future_predictions.csv")
print(f"  - {PRED_DIR}/future_predictions.png")

print("\n" + "=" * 80)
print("✅ 미래 예측 완료!")
print("=" * 80)

