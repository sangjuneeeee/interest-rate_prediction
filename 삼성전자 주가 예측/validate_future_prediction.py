"""
미래 예측 검증 - 과거 시점에서 미래 예측하여 정확도 검증
Walk-forward validation 방식
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
VIS_DIR = 'visualizations'
PRED_DIR = 'predictions'
os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

print("=" * 80)
print("미래 예측 검증 (Walk-forward Validation)")
print("=" * 80)

# 데이터 로드
print("\n📊 데이터 로드 중...")
df = pd.read_csv(f'{DATA_DIR}/merged_data.csv', index_col=0, parse_dates=True)
df = df.sort_index()
print(f"✅ 데이터 로드 완료: {len(df)}개 행, {len(df.columns)}개 변수")

# 특징 공학 함수


def create_features(df_input):
    """특징 공학"""
    df_features = df_input.copy()

    lag_periods = [1, 2, 3, 5, 7, 10, 14, 21, 30]
    key_features = ['Samsung_Price', 'KOSPI', 'SK_Hynix', 'NVIDIA', 'Apple',
                    'KRW_USD', 'SOXX', 'SMH', 'NASDAQ']

    for feature in key_features:
        if feature in df_features.columns:
            for lag in lag_periods:
                df_features[f'{feature}_lag{lag}'] = df_features[feature].shift(
                    lag)

    ma_periods = [7, 14, 30, 60, 90]
    for feature in key_features:
        if feature in df_features.columns:
            for period in ma_periods:
                df_features[f'{feature}_ma{period}'] = df_features[feature].rolling(
                    window=period).mean()

    for feature in key_features:
        if feature in df_features.columns:
            df_features[f'{feature}_return'] = df_features[feature].pct_change()
            df_features[f'{feature}_return7'] = df_features[feature].pct_change(
                periods=7)
            df_features[f'{feature}_return30'] = df_features[feature].pct_change(
                periods=30)

    for feature in key_features:
        if feature in df_features.columns:
            df_features[f'{feature}_vol7'] = df_features[feature].rolling(
                window=7).std()
            df_features[f'{feature}_vol30'] = df_features[feature].rolling(
                window=30).std()

    relative_features = ['KOSPI', 'SK_Hynix',
                         'NVIDIA', 'Apple', 'SOXX', 'SMH', 'NASDAQ']
    for feature in relative_features:
        if feature in df_features.columns and 'Samsung_Price' in df_features.columns:
            df_features[f'Samsung_Price_to_{feature}'] = df_features['Samsung_Price'] / \
                df_features[feature]

    df_features = df_features.replace([np.inf, -np.inf], np.nan)
    return df_features


# Walk-forward validation
print("\n🔄 Walk-forward Validation 시작...")
print("  방식: 과거 시점에서 그 시점의 과거 데이터로 학습 → 미래 예측 → 실제값과 비교")

# 검증 설정
validation_start = '2023-01-01'  # 검증 시작 시점
validation_end = '2025-11-01'   # 검증 종료 시점
prediction_horizon = 22  # 22 영업일 (약 1개월) 예측

# 검증 시점들 (월별로)
validation_dates = pd.bdate_range(
    start=validation_start, end=validation_end, freq='MS')  # 매월 첫 영업일

results = []

for val_date in validation_dates:
    print(f"\n📅 검증 시점: {val_date.strftime('%Y-%m-%d')}")

    # 이 시점까지의 데이터만 사용 (과거 데이터)
    train_data = df[df.index < val_date].copy()

    if len(train_data) < 500:  # 최소 데이터 필요
        print(f"  ⚠️  데이터 부족 ({(len(train_data))}개), 건너뜀")
        continue

    # 특징 공학
    train_features = create_features(train_data)
    train_features = train_features.dropna()

    if len(train_features) < 300:
        print(f"  ⚠️  특징 데이터 부족, 건너뜀")
        continue

    # 목표 변수
    target = 'Samsung_Price'
    feature_cols = [col for col in train_features.columns if col !=
                    target and not col.startswith('Samsung_Price')]

    # 시차 변수 등 추가 특징 선택
    all_features = []
    for col in train_features.columns:
        if col != target and ('lag' in col or 'ma' in col or 'return' in col or 'vol' in col or 'to_' in col):
            all_features.append(col)

    if len(all_features) == 0:
        # 기본 특징 사용
        all_features = feature_cols[:50]  # 상위 50개만

    X_train = train_features[all_features]
    y_train = train_features[target]

    # 최소 데이터 확인
    if len(X_train) < 200:
        print(f"  ⚠️  학습 데이터 부족, 건너뜀")
        continue

    # 모델 학습
    try:
        rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)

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

        # 미래 예측 (이 시점부터 22 영업일)
        pred_dates = pd.bdate_range(
            start=val_date, periods=prediction_horizon, freq='B')

        # 예측을 위한 현재 데이터
        current_data = train_data.copy()
        predictions_list = []
        actual_values = []

        for i, pred_date in enumerate(pred_dates):
            if pred_date not in df.index:
                break

            # 현재 시점의 특징 준비
            current_features = create_features(current_data)
            current_features = current_features.dropna()

            if len(current_features) == 0:
                break

            # 최신 행 사용
            latest_row = current_features.iloc[-1:][all_features].copy()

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

                predictions_list.append(ensemble_pred)

                # 실제값
                if pred_date in df.index:
                    actual_values.append(df.loc[pred_date, target])
                else:
                    actual_values.append(np.nan)

                # 다음 예측을 위해 데이터 업데이트
                new_row = current_data.iloc[-1:].copy()
                new_row.index = [pred_date]
                new_row[target] = ensemble_pred

                # 다른 지표들 업데이트 (최근 트렌드 기반)
                for col in ['KOSPI', 'SK_Hynix', 'NVIDIA', 'Apple', 'SOXX', 'SMH', 'NASDAQ', 'KRW_USD']:
                    if col in new_row.columns:
                        if len(current_data) >= 10:
                            recent_trend = current_data[col].tail(
                                10).pct_change().mean()
                            if not pd.isna(recent_trend) and abs(recent_trend) < 0.1:
                                new_row[col] = current_data[col].iloc[-1] * \
                                    (1 + recent_trend)
                            else:
                                new_row[col] = current_data[col].iloc[-1]
                        else:
                            new_row[col] = current_data[col].iloc[-1]

                current_data = pd.concat([current_data, new_row])
                current_data = current_data.sort_index()

            except Exception as e:
                break

        # 결과 저장
        if len(predictions_list) > 0 and len(actual_values) > 0:
            valid_mask = ~pd.isna(actual_values)
            if valid_mask.sum() > 0:
                preds = np.array(predictions_list)[valid_mask]
                actuals = np.array(actual_values)[valid_mask]

                if len(preds) > 0:
                    r2 = r2_score(actuals, preds)
                    rmse = np.sqrt(mean_squared_error(actuals, preds))
                    mae = mean_absolute_error(actuals, preds)

                    results.append({
                        'validation_date': val_date,
                        'prediction_days': len(preds),
                        'r2': r2,
                        'rmse': rmse,
                        'mae': mae,
                        'predictions': preds,
                        'actuals': actuals
                    })

                    print(
                        f"  ✅ 예측 완료: {len(preds)}일, R² = {r2:.4f}, RMSE = {rmse:.0f}원")

    except Exception as e:
        print(f"  ❌ 오류: {e}")
        continue

# 결과 분석
if len(results) > 0:
    print("\n" + "=" * 80)
    print("📊 검증 결과 요약")
    print("=" * 80)

    results_df = pd.DataFrame([{
        'validation_date': r['validation_date'],
        'prediction_days': r['prediction_days'],
        'r2': r['r2'],
        'rmse': r['rmse'],
        'mae': r['mae']
    } for r in results])

    print(f"\n총 검증 시점: {len(results)}개")
    print(f"\n평균 성능:")
    print(f"  평균 R²: {results_df['r2'].mean():.4f}")
    print(f"  평균 RMSE: {results_df['rmse'].mean():.0f}원")
    print(f"  평균 MAE: {results_df['mae'].mean():.0f}원")

    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # R² 분포
    axes[0, 0].hist(results_df['r2'], bins=20, alpha=0.7,
                    color='#1f77b4', edgecolor='black')
    axes[0, 0].axvline(results_df['r2'].mean(), color='red', linestyle='--',
                       linewidth=2, label=f'평균: {results_df["r2"].mean():.4f}')
    axes[0, 0].set_xlabel('R²', fontsize=12)
    axes[0, 0].set_ylabel('빈도', fontsize=12)
    axes[0, 0].set_title('R² 분포', fontsize=14, pad=15)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # RMSE 분포
    axes[0, 1].hist(results_df['rmse'], bins=20, alpha=0.7,
                    color='#ff7f0e', edgecolor='black')
    axes[0, 1].axvline(results_df['rmse'].mean(), color='red', linestyle='--',
                       linewidth=2, label=f'평균: {results_df["rmse"].mean():.0f}원')
    axes[0, 1].set_xlabel('RMSE (원)', fontsize=12)
    axes[0, 1].set_ylabel('빈도', fontsize=12)
    axes[0, 1].set_title('RMSE 분포', fontsize=14, pad=15)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # R² 시계열
    axes[1, 0].plot(results_df['validation_date'], results_df['r2'],
                    marker='o', linewidth=2, markersize=6, color='#2ca02c')
    axes[1, 0].axhline(results_df['r2'].mean(), color='red', linestyle='--',
                       linewidth=2, alpha=0.7, label=f'평균: {results_df["r2"].mean():.4f}')
    axes[1, 0].set_xlabel('검증 시점', fontsize=12)
    axes[1, 0].set_ylabel('R²', fontsize=12)
    axes[1, 0].set_title('R² 시계열 (시간에 따른 예측 정확도)', fontsize=14, pad=15)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # RMSE 시계열
    axes[1, 1].plot(results_df['validation_date'], results_df['rmse'],
                    marker='s', linewidth=2, markersize=6, color='#d62728')
    axes[1, 1].axhline(results_df['rmse'].mean(), color='red', linestyle='--',
                       linewidth=2, alpha=0.7, label=f'평균: {results_df["rmse"].mean():.0f}원')
    axes[1, 1].set_xlabel('검증 시점', fontsize=12)
    axes[1, 1].set_ylabel('RMSE (원)', fontsize=12)
    axes[1, 1].set_title('RMSE 시계열 (시간에 따른 예측 오차)', fontsize=14, pad=15)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/future_prediction_validation.png',
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✅ 시각화 저장: {VIS_DIR}/future_prediction_validation.png")

    # 결과 저장
    results_df.to_csv(f'{PRED_DIR}/validation_results.csv', index=False)
    print(f"✅ 결과 저장: {PRED_DIR}/validation_results.csv")

else:
    print("\n⚠️  검증 결과가 없습니다.")

print("\n" + "=" * 80)
print("✅ 미래 예측 검증 완료!")
print("=" * 80)
