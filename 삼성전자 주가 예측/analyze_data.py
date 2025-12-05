"""
삼성전자 주가 예측 프로젝트 - 데이터 분석 스크립트
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# 디렉토리 설정
DATA_DIR = 'data'
VIS_DIR = 'visualizations'
os.makedirs(VIS_DIR, exist_ok=True)

print("=" * 80)
print("삼성전자 주가 예측 프로젝트 - 데이터 분석")
print("=" * 80)

# 데이터 로드
print("\n📊 데이터 로드 중...")
df = pd.read_csv(f'{DATA_DIR}/merged_data.csv', index_col=0, parse_dates=True)
df = df.sort_index()
print(f"✅ 데이터 로드 완료: {len(df)}개 행, {len(df.columns)}개 변수")

# 1. 데이터 품질 평가
print("\n" + "=" * 80)
print("1. 데이터 품질 평가")
print("=" * 80)

print("\n📋 데이터 기본 정보:")
print(df.info())

print("\n📊 결측치 확인:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    '결측치 수': missing,
    '결측치 비율(%)': missing_pct
})
missing_df = missing_df[missing_df['결측치 수'] >
                        0].sort_values('결측치 수', ascending=False)
if len(missing_df) > 0:
    print(missing_df)
else:
    print("✅ 결측치 없음")

print("\n📈 데이터 통계 요약:")
print(df.describe())

# 2. 상관관계 분석
print("\n" + "=" * 80)
print("2. 상관관계 분석")
print("=" * 80)

target = 'Samsung_Price'
features = [col for col in df.columns if col != target]

correlations = {}
for feature in features:
    corr = df[[target, feature]].corr().iloc[0, 1]
    correlations[feature] = corr

corr_df = pd.DataFrame({
    '변수': list(correlations.keys()),
    '상관계수': list(correlations.values())
}).sort_values('상관계수', key=abs, ascending=False)

print("\n📊 삼성전자 주가와 각 변수의 상관계수:")
print(corr_df.to_string(index=False))

# 상관계수 히트맵
print("\n📈 상관계수 히트맵 생성 중...")
plt.figure(figsize=(16, 14))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('변수 간 상관계수 히트맵', fontsize=16, pad=20)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 저장 완료: {VIS_DIR}/correlation_heatmap.png")

# 삼성전자 주가와 상위 상관관계 변수 시각화
print("\n📈 상위 상관관계 변수 시각화 중...")
top_corr = corr_df.head(8)
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, (_, row) in enumerate(top_corr.iterrows()):
    feature = row['변수']
    corr = row['상관계수']

    axes[idx].scatter(df[feature], df[target], alpha=0.5, s=10)
    axes[idx].set_xlabel(feature, fontsize=10)
    axes[idx].set_ylabel('Samsung_Price', fontsize=10)
    axes[idx].set_title(f'{feature}\n(상관계수: {corr:.3f})', fontsize=11)
    axes[idx].grid(True, alpha=0.3)

plt.suptitle('삼성전자 주가와 상위 상관관계 변수', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/top_correlations.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 저장 완료: {VIS_DIR}/top_correlations.png")

# 3. 시계열 분석
print("\n" + "=" * 80)
print("3. 시계열 분석")
print("=" * 80)

# 삼성전자 주가 시계열
print("\n📈 삼성전자 주가 시계열 그래프 생성 중...")
plt.figure(figsize=(16, 6))
plt.plot(df.index, df[target], linewidth=1.5, color='#1f77b4')
plt.title('삼성전자 주가 시계열 (2010-2025)', fontsize=16, pad=20)
plt.xlabel('날짜', fontsize=12)
plt.ylabel('주가 (원)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/samsung_price_timeseries.png',
            dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 저장 완료: {VIS_DIR}/samsung_price_timeseries.png")

print("\n" + "=" * 80)
print("✅ 데이터 분석 완료!")
print("=" * 80)
