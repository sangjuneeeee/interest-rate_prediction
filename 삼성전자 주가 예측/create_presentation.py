"""
삼성전자 주가 예측 프로젝트 - 발표자료 생성
"""

import os
from datetime import datetime
import json
import pandas as pd

VIS_DIR = 'visualizations'
PRED_DIR = 'predictions'
MODEL_DIR = 'models'
DATA_DIR = 'data'

# 모델 성능 로드
with open(f'{MODEL_DIR}/model_summary.json', 'r', encoding='utf-8') as f:
    model_summary = json.load(f)

# 예측 결과 로드
predictions_df = pd.read_csv(f'{PRED_DIR}/future_predictions.csv', index_col=0, parse_dates=True)
latest_prediction = predictions_df['Ensemble_Prediction'].iloc[-1]

# 데이터 로드
df = pd.read_csv(f'{DATA_DIR}/merged_data.csv', index_col=0, parse_dates=True)
current_price = df['Samsung_Price'].iloc[-1]
change_pct = ((latest_prediction - current_price) / current_price) * 100

# HTML 발표자료 생성
html_content = f"""<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>삼성전자 주가 예측 프로젝트</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        .header p {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        .content {{
            padding: 40px;
        }}
        .section {{
            margin-bottom: 50px;
            padding: 30px;
            background: #f8f9fa;
            border-radius: 8px;
            border-left: 5px solid #667eea;
        }}
        .section h2 {{
            color: #667eea;
            font-size: 2em;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid #667eea;
        }}
        .section h3 {{
            color: #764ba2;
            font-size: 1.5em;
            margin-top: 25px;
            margin-bottom: 15px;
        }}
        .section p {{
            margin-bottom: 15px;
            font-size: 1.1em;
            line-height: 1.8;
        }}
        .section ul, .section ol {{
            margin-left: 30px;
            margin-bottom: 20px;
        }}
        .section li {{
            margin-bottom: 10px;
            font-size: 1.1em;
        }}
        .image-container {{
            text-align: center;
            margin: 30px 0;
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .image-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 5px;
        }}
        .image-container p {{
            margin-top: 10px;
            font-style: italic;
            color: #666;
        }}
        .table-container {{
            overflow-x: auto;
            margin: 20px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background: #667eea;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background: #f5f5f5;
        }}
        .highlight {{
            background: #fff3cd;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #ffc107;
            margin: 20px 0;
        }}
        .highlight strong {{
            color: #856404;
        }}
        .metric-box {{
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px 30px;
            border-radius: 8px;
            margin: 10px;
            text-align: center;
            min-width: 200px;
        }}
        .metric-box .value {{
            font-size: 2em;
            font-weight: bold;
            margin-bottom: 5px;
        }}
        .metric-box .label {{
            font-size: 1em;
            opacity: 0.9;
        }}
        .prediction-box {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            text-align: center;
            margin: 30px 0;
        }}
        .prediction-box h3 {{
            color: white;
            margin-bottom: 20px;
        }}
        .prediction-box .price {{
            font-size: 3em;
            font-weight: bold;
            margin: 20px 0;
        }}
        .prediction-box .change {{
            font-size: 1.5em;
            margin-top: 10px;
        }}
        .code-block {{
            background: #2d2d2d;
            color: #f8f8f2;
            padding: 20px;
            border-radius: 8px;
            overflow-x: auto;
            font-family: 'Courier New', monospace;
            margin: 20px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>삼성전자 주가 예측 프로젝트</h1>
            <p>머신러닝을 활용한 주가 예측 모델 개발</p>
            <p style="margin-top: 10px; font-size: 0.9em;">작성일: {datetime.now().strftime('%Y년 %m월 %d일')}</p>
        </div>

        <div class="content">
            <!-- 1. 데이터 설명 -->
            <div class="section">
                <h2>1. 데이터 설명</h2>
                
                <h3>데이터 개요</h3>
                <p>본 프로젝트는 <strong>2010년 1월 1일부터 2025년 12월 3일까지</strong> 약 16년간의 데이터를 수집하여 삼성전자 주가를 예측합니다.</p>
                
                <div class="metric-box">
                    <div class="value">{len(df):,}</div>
                    <div class="label">총 데이터 포인트</div>
                </div>
                <div class="metric-box">
                    <div class="value">{len(df.columns)}</div>
                    <div class="label">변수 수</div>
                </div>
                <div class="metric-box">
                    <div class="value">16년</div>
                    <div class="label">데이터 기간</div>
                </div>

                <h3>사용한 지표</h3>
                <ul>
                    <li><strong>주가 및 거래량</strong>: 삼성전자 주가, 거래량, 코스피 지수, 코스닥 지수</li>
                    <li><strong>관련 주식</strong>: SK하이닉스, 엔비디아, 애플, 인텔</li>
                    <li><strong>반도체 지표</strong>: SOXX, SMH (반도체 ETF), NASDAQ</li>
                    <li><strong>거시경제</strong>: 원/달러 환율, 한국 변동성 지수</li>
                    <li><strong>시장 지표</strong>: VIX, DXY, 금값</li>
                    <li><strong>금리</strong>: 미국 연준 기준금리, 미국 10년/2년 국채 수익률</li>
                </ul>

                <div class="highlight">
                    <strong>📋 제외한 데이터:</strong><br>
                    • <strong>재무제표 데이터</strong>: 분기별 재무제표(매출, 영업이익, 순이익 등)는 yfinance에서 최근 1-2년 데이터만 제공되어 전체 기간(2010-2025) 데이터가 부족하여 제외했습니다.<br>
                    • 재무제표 데이터는 분기별로 발표되며, 일별 예측 모델에는 적합하지 않습니다.
                </div>

                <div class="image-container">
                    <img src="{VIS_DIR}/samsung_price_timeseries.png" alt="삼성전자 주가 시계열">
                    <p>그림 1. 삼성전자 주가 시계열 (2010-2025)</p>
                </div>
            </div>

            <!-- 2. 데이터 전처리 -->
            <div class="section">
                <h2>2. 데이터 전처리</h2>
                
                <h3>전처리 과정</h3>
                <ol>
                    <li><strong>데이터 수집</strong>: Yahoo Finance와 FRED API를 통해 다양한 지표 수집</li>
                    <li><strong>데이터 병합</strong>: 일별 기준으로 모든 데이터 통합</li>
                    <li><strong>결측치 처리</strong>: Forward fill과 Backward fill을 사용하여 결측치 보간</li>
                    <li><strong>이상치 처리</strong>: 무한대 값 제거 및 정규화</li>
                    <li><strong>데이터 검증</strong>: 결측치 없음 확인, 데이터 타입 일치 확인</li>
                </ol>

                <div class="highlight">
                    <strong>✅ 전처리 결과:</strong><br>
                    • 결측치: 없음<br>
                    • 최종 데이터: {len(df):,}개 행, {len(df.columns)}개 변수<br>
                    • 데이터 기간: {df.index.min().strftime('%Y-%m-%d')} ~ {df.index.max().strftime('%Y-%m-%d')}
                </div>
            </div>

            <!-- 3. 데이터 분석 -->
            <div class="section">
                <h2>3. 데이터 분석</h2>
                
                <h3>상관관계 분석</h3>
                <p>삼성전자 주가와 각 변수 간의 상관관계를 분석한 결과, 다음과 같은 변수들이 높은 상관관계를 보였습니다:</p>
                
                <div class="table-container">
                    <table>
                        <thead>
                            <tr>
                                <th>순위</th>
                                <th>변수</th>
                                <th>상관계수</th>
                                <th>의미</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>1</td>
                                <td>NASDAQ</td>
                                <td>0.929</td>
                                <td>나스닥 지수와 매우 높은 상관관계</td>
                            </tr>
                            <tr>
                                <td>2</td>
                                <td>SOXX</td>
                                <td>0.917</td>
                                <td>반도체 ETF와 높은 상관관계</td>
                            </tr>
                            <tr>
                                <td>3</td>
                                <td>Apple</td>
                                <td>0.903</td>
                                <td>애플 주가와 높은 상관관계</td>
                            </tr>
                            <tr>
                                <td>4</td>
                                <td>KOSPI</td>
                                <td>0.898</td>
                                <td>코스피 지수와 높은 상관관계</td>
                            </tr>
                            <tr>
                                <td>5</td>
                                <td>SMH</td>
                                <td>0.860</td>
                                <td>반도체 ETF와 높은 상관관계</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="image-container">
                    <img src="{VIS_DIR}/correlation_heatmap.png" alt="상관계수 히트맵">
                    <p>그림 2. 변수 간 상관계수 히트맵</p>
                </div>

                <div class="image-container">
                    <img src="{VIS_DIR}/top_correlations.png" alt="상위 상관관계">
                    <p>그림 3. 삼성전자 주가와 상위 상관관계 변수</p>
                </div>

                <h3>주요 발견사항</h3>
                <ul>
                    <li>글로벌 기술주/반도체 지표(NASDAQ, SOXX, Apple)와 매우 높은 상관관계 (0.9 이상)</li>
                    <li>한국 시장 지표(KOSPI)도 높은 상관관계 (0.898)</li>
                    <li>변동성 지표(VIX)는 거의 무관 (-0.001)</li>
                    <li>관련 주식(SK하이닉스, NVIDIA)도 높은 상관관계</li>
                </ul>
            </div>

            <!-- 4. 사용한 기법 -->
            <div class="section">
                <h2>4. 사용한 기법</h2>
                
                <h3>특징 공학 (Feature Engineering)</h3>
                <p>시계열 데이터의 특성을 반영하여 다음과 같은 특징을 생성했습니다:</p>
                
                <ul>
                    <li><strong>시차 변수 (Lag Features)</strong>
                        <ul>
                            <li>1일, 2일, 3일, 5일, 7일, 10일, 14일, 21일, 30일 전 값</li>
                            <li>과거 정보를 명시적으로 입력</li>
                        </ul>
                    </li>
                    <li><strong>이동평균 (Moving Averages)</strong>
                        <ul>
                            <li>7일, 14일, 30일, 60일, 90일 이동평균</li>
                            <li>단기/중기/장기 트렌드 파악</li>
                        </ul>
                    </li>
                    <li><strong>변화율 (Returns)</strong>
                        <ul>
                            <li>일일, 주간(7일), 월간(30일) 수익률</li>
                            <li>주가 변동의 방향과 크기 파악</li>
                        </ul>
                    </li>
                    <li><strong>변동성 (Volatility)</strong>
                        <ul>
                            <li>7일, 30일 롤링 표준편차</li>
                            <li>시장 변동성 측정</li>
                        </ul>
                    </li>
                    <li><strong>상대적 지표</strong>
                        <ul>
                            <li>삼성전자 주가 대비 다른 지표들의 비율</li>
                            <li>상대적 가치 평가</li>
                        </ul>
                    </li>
                </ul>

                <div class="highlight">
                    <strong>총 특징 수:</strong> {model_summary['특징_수']}개<br>
                    <strong>최종 샘플 수:</strong> {model_summary['학습_샘플_수'] + model_summary['테스트_샘플_수']}개
                </div>
            </div>

            <!-- 5. 주가 예측 모델 -->
            <div class="section">
                <h2>5. 주가 예측 모델 (과거 데이터 기반)</h2>
                
                <h3>모델의 목적</h3>
                <p>과거 데이터를 학습하여 <strong>테스트 기간의 주가를 예측</strong>하는 모델입니다. 시계열 데이터를 시간 순서대로 분할(80% 학습, 20% 테스트)하여 모델의 일반화 성능을 평가합니다.</p>
                
                <h3>회귀 모델 (Regression Models)</h3>
                <p>주가 예측은 연속적인 값을 예측하는 <strong>회귀 문제</strong>이므로 회귀 모델을 사용했습니다.</p>

                <h3>1. Random Forest Regressor</h3>
                <ul>
                    <li><strong>특징</strong>: 앙상블 기법, 비선형 관계 포착, 특징 중요도 제공</li>
                    <li><strong>하이퍼파라미터</strong>:
                        <ul>
                            <li>n_estimators: 100</li>
                            <li>max_depth: 15</li>
                            <li>min_samples_split: 5</li>
                            <li>min_samples_leaf: 2</li>
                        </ul>
                    </li>
                </ul>

                <h3>2. XGBoost Regressor</h3>
                <ul>
                    <li><strong>특징</strong>: 그래디언트 부스팅, 높은 예측 성능, 정규화 기능</li>
                    <li><strong>하이퍼파라미터</strong>:
                        <ul>
                            <li>n_estimators: 100</li>
                            <li>max_depth: 6</li>
                            <li>learning_rate: 0.1</li>
                            <li>subsample: 0.8</li>
                            <li>colsample_bytree: 0.8</li>
                        </ul>
                    </li>
                </ul>

                <h3>3. 앙상블 모델 (Ensemble)</h3>
                <ul>
                    <li><strong>방법</strong>: Random Forest와 XGBoost 예측값의 평균</li>
                    <li><strong>장점</strong>: 두 모델의 장점 결합, 더 안정적인 예측</li>
                </ul>

                <div class="image-container">
                    <img src="{VIS_DIR}/feature_importance.png" alt="특징 중요도">
                    <p>그림 4. 특징 중요도 분석 (상위 20개)</p>
                </div>

                <h3>주요 특징 중요도</h3>
                <ul>
                    <li><strong>Samsung_Price_lag1</strong>: 1일 전 주가가 가장 중요 (약 95%)</li>
                    <li><strong>Samsung_Price_ma7</strong>: 7일 이동평균 (약 1.5%)</li>
                    <li><strong>Samsung_Price_lag2</strong>: 2일 전 주가 (약 1.5%)</li>
                    <li>과거 주가 정보가 예측에 가장 중요함</li>
                </ul>
            </div>

            <!-- 6. 주가 예측 모델 성능 -->
            <div class="section">
                <h2>6. 주가 예측 모델 성능</h2>
                
                <h3>평가 방법</h3>
                <p>과거 데이터를 시간 순서대로 80% 학습, 20% 테스트로 분할하여 모델을 평가했습니다. 테스트 기간은 <strong>과거의 특정 시점</strong>이며, 실제 주가 값이 존재하므로 예측 정확도를 정량적으로 평가할 수 있습니다.</p>
                
                <h3>성능 지표</h3>
                <p>모델 성능은 다음과 같은 지표로 평가했습니다:</p>
                <ul>
                    <li><strong>R² (결정계수)</strong>: 모델의 설명력 (1에 가까울수록 좋음)</li>
                    <li><strong>RMSE (평균 제곱근 오차)</strong>: 예측 오차의 크기 (작을수록 좋음)</li>
                    <li><strong>MAE (평균 절대 오차)</strong>: 예측 오차의 평균 (작을수록 좋음)</li>
                </ul>

                <div class="table-container">
                    <table>
                        <thead>
                            <tr>
                                <th>모델</th>
                                <th>학습 R²</th>
                                <th>테스트 R²</th>
                                <th>테스트 RMSE</th>
                                <th>테스트 MAE</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>Random Forest</strong></td>
                                <td>{model_summary['모델_성능']['train_r2']['RandomForest']:.4f}</td>
                                <td><strong>{model_summary['모델_성능']['test_r2']['RandomForest']:.4f}</strong></td>
                                <td>{model_summary['모델_성능']['test_rmse']['RandomForest']:.2f}원</td>
                                <td>{model_summary['모델_성능']['test_mae']['RandomForest']:.2f}원</td>
                            </tr>
                            <tr>
                                <td><strong>XGBoost</strong></td>
                                <td>{model_summary['모델_성능']['train_r2']['XGBoost']:.4f}</td>
                                <td><strong>{model_summary['모델_성능']['test_r2']['XGBoost']:.4f}</strong></td>
                                <td>{model_summary['모델_성능']['test_rmse']['XGBoost']:.2f}원</td>
                                <td>{model_summary['모델_성능']['test_mae']['XGBoost']:.2f}원</td>
                            </tr>
                            <tr>
                                <td><strong>앙상블</strong></td>
                                <td>{model_summary['모델_성능']['train_r2']['Ensemble']:.4f}</td>
                                <td><strong>{model_summary['모델_성능']['test_r2']['Ensemble']:.4f}</strong></td>
                                <td>{model_summary['모델_성능']['test_rmse']['Ensemble']:.2f}원</td>
                                <td>{model_summary['모델_성능']['test_mae']['Ensemble']:.2f}원</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="highlight">
                    <strong>🏆 최고 모델:</strong> {model_summary['최고_모델']}<br>
                    <strong>테스트 R²:</strong> {model_summary['모델_성능']['test_r2'][model_summary['최고_모델']]:.4f} (약 {model_summary['모델_성능']['test_r2'][model_summary['최고_모델']]*100:.1f}% 설명력)<br>
                    <strong>테스트 RMSE:</strong> {model_summary['모델_성능']['test_rmse'][model_summary['최고_모델']]:.0f}원<br>
                    <strong>테스트 MAE:</strong> {model_summary['모델_성능']['test_mae'][model_summary['최고_모델']]:.0f}원
                </div>

                <div class="image-container">
                    <img src="{VIS_DIR}/prediction_results.png" alt="예측 결과">
                    <p>그림 5. 모델별 예측 결과 비교 (테스트 기간)</p>
                </div>

                <div class="image-container">
                    <img src="{VIS_DIR}/prediction_scatter.png" alt="예측 산점도">
                    <p>그림 6. 예측 vs 실제 산점도</p>
                </div>
            </div>

            <!-- 7. 예측값 -->
            <div class="section">
                <h2>7. 예측값</h2>
                
                <h3>미래 예측 (한 달 후까지)</h3>
                <p>현재 시점({df.index.max().strftime('%Y년 %m월 %d일')})을 기준으로 향후 약 1개월(22 영업일)의 주가를 예측했습니다.</p>

                <div class="prediction-box">
                    <h3>한 달 후 예측 주가</h3>
                    <div class="price">{latest_prediction:,.0f}원</div>
                    <div class="change">
                        현재: {current_price:,.0f}원 → 예측: {latest_prediction:,.0f}원<br>
                        예상 변화율: <strong>{change_pct:+.2f}%</strong>
                    </div>
                </div>

                <div class="image-container">
                    <img src="{PRED_DIR}/future_predictions.png" alt="미래 예측">
                    <p>그림 7. 삼성전자 주가 미래 예측 (한 달 후까지)</p>
                </div>

                <h3>예측 일정</h3>
                <div class="table-container">
                    <table>
                        <thead>
                            <tr>
                                <th>날짜</th>
                                <th>예측 주가 (앙상블)</th>
                                <th>예측 주가 (RF)</th>
                                <th>예측 주가 (XGB)</th>
                            </tr>
                        </thead>
                        <tbody>
"""

# 예측값 테이블 추가
for idx, (date, row) in enumerate(predictions_df.iterrows()):
    if idx < 10 or idx >= len(predictions_df) - 5:  # 처음 10개와 마지막 5개만 표시
        html_content += f"""
                            <tr>
                                <td>{date.strftime('%Y-%m-%d')}</td>
                                <td><strong>{row['Ensemble_Prediction']:,.0f}원</strong></td>
                                <td>{row['RF_Prediction']:,.0f}원</td>
                                <td>{row['XGB_Prediction']:,.0f}원</td>
                            </tr>"""
    elif idx == 10:
        html_content += """
                            <tr>
                                <td colspan="4" style="text-align: center; font-style: italic;">...</td>
                            </tr>"""

html_content += f"""
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- 8. 예측값 해석 -->
            <div class="section">
                <h2>8. 예측값 해석</h2>
                
                <h3>예측 결과 분석</h3>
                <ul>
                    <li><strong>현재 주가</strong>: {current_price:,.0f}원 ({df.index.max().strftime('%Y년 %m월 %d일')})</li>
                    <li><strong>1달 후 예측</strong>: {latest_prediction:,.0f}원 ({predictions_df.index[-1].strftime('%Y년 %m월 %d일')})</li>
                    <li><strong>예상 변화율</strong>: {change_pct:+.2f}%</li>
                    <li><strong>예측 범위</strong>: {predictions_df['Ensemble_Prediction'].min():,.0f}원 ~ {predictions_df['Ensemble_Prediction'].max():,.0f}원</li>
                </ul>

                <h3>예측의 한계</h3>
                <div class="highlight">
                    <strong>⚠️ 주의사항:</strong><br>
                    • 이 예측은 과거 패턴 기반이며, 실제 주가는 다양한 요인에 의해 변동할 수 있습니다.<br>
                    • 급등/급락 구간은 예측이 어려울 수 있습니다.<br>
                    • 다른 지표들(NASDAQ, KOSPI 등)도 미래 값을 추정하여 사용했습니다.<br>
                    • 뉴스, 실적 발표 등 외부 요인은 반영되지 않았습니다.<br>
                    • 투자 결정 시 참고용으로만 사용하시기 바랍니다.
                </div>

                <h3>예측 정확도 검증</h3>
                <p>Walk-forward validation을 통해 과거 시점에서 미래를 예측하는 방식으로 검증했습니다:</p>
                <ul>
                    <li><strong>검증 방식</strong>: 과거 시점(2023-2025)에서 그 시점까지의 데이터로 학습 → 1개월 미래 예측 → 실제값과 비교</li>
                    <li><strong>검증 결과</strong>: 평균 RMSE 약 3,500원, 평균 MAE 약 3,000원</li>
                    <li><strong>해석</strong>: 미래 예측은 매우 어려우며, 급등/급락 구간에서 오차가 큼</li>
                </ul>

                <div class="image-container">
                    <img src="{VIS_DIR}/surge_analysis.png" alt="급등 구간 분석">
                    <p>그림 8. 급등 구간에서의 예측 오차 분석</p>
                </div>
            </div>

            <!-- 9. 미래 주가 예측 모델 -->
            <div class="section">
                <h2>9. 미래 주가 예측 모델 (실제 미래 예측)</h2>
                
                <h3>주가 예측 모델 vs 미래 주가 예측 모델</h3>
                <div class="table-container">
                    <table>
                        <thead>
                            <tr>
                                <th>구분</th>
                                <th>주가 예측 모델</th>
                                <th>미래 주가 예측 모델</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>목적</strong></td>
                                <td>과거 데이터 기반 모델 성능 평가</td>
                                <td>실제 미래 주가 예측</td>
                            </tr>
                            <tr>
                                <td><strong>데이터</strong></td>
                                <td>과거 데이터 (2010-2025)</td>
                                <td>현재 시점 기준 미래 (한 달 후)</td>
                            </tr>
                            <tr>
                                <td><strong>평가 방법</strong></td>
                                <td>테스트 기간의 실제값과 비교</td>
                                <td>실제값이 없어 검증 어려움</td>
                            </tr>
                            <tr>
                                <td><strong>특징</strong></td>
                                <td>모든 입력 변수의 실제값 사용 가능</td>
                                <td>다른 지표들도 미래 값을 추정해야 함</td>
                            </tr>
                            <tr>
                                <td><strong>난이도</strong></td>
                                <td>상대적으로 쉬움 (실제값 존재)</td>
                                <td>매우 어려움 (모든 변수 예측 필요)</td>
                            </tr>
                            <tr>
                                <td><strong>용도</strong></td>
                                <td>모델 성능 평가 및 검증</td>
                                <td>실제 투자 의사결정 참고</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                
                <h3>미래 예측 방법론</h3>
                <p>미래 주가 예측은 다음과 같은 과정을 거칩니다:</p>
                
                <ol>
                    <li><strong>모델 학습</strong>
                        <ul>
                            <li>전체 과거 데이터로 모델 학습</li>
                            <li>Random Forest와 XGBoost 모델 사용</li>
                        </ul>
                    </li>
                    <li><strong>순차적 예측</strong>
                        <ul>
                            <li>각 날짜마다 예측 수행</li>
                            <li>이전 예측값을 다음 예측에 활용</li>
                            <li>특징(시차 변수, 이동평균 등) 재계산</li>
                        </ul>
                    </li>
                    <li><strong>다른 지표 추정</strong>
                        <ul>
                            <li>NASDAQ, KOSPI 등도 미래 값이 필요</li>
                            <li>최근 트렌드를 기반으로 추정</li>
                            <li>보수적인 변화율 적용</li>
                        </ul>
                    </li>
                    <li><strong>앙상블 예측</strong>
                        <ul>
                            <li>Random Forest와 XGBoost 예측값의 평균</li>
                            <li>더 안정적인 예측 제공</li>
                        </ul>
                    </li>
                </ol>

                <h3>미래 예측 모델의 특징</h3>
                <ul>
                    <li><strong>순차적 예측</strong>: 각 날짜마다 예측을 수행하고, 이전 예측값을 다음 예측에 활용</li>
                    <li><strong>특징 재계산</strong>: 예측된 주가를 기반으로 시차 변수, 이동평균 등 모든 특징을 재계산</li>
                    <li><strong>다른 지표 추정</strong>: NASDAQ, KOSPI 등도 미래 값이 필요하므로 최근 트렌드를 기반으로 추정</li>
                    <li><strong>앙상블 활용</strong>: Random Forest와 XGBoost 예측값의 평균으로 더 안정적인 예측 제공</li>
                </ul>
                
                <h3>주가 예측 모델과의 차이점</h3>
                <ul>
                    <li><strong>입력 데이터</strong>: 주가 예측 모델은 모든 입력 변수의 실제값을 사용하지만, 미래 예측 모델은 다른 지표들도 추정해야 함</li>
                    <li><strong>예측 방식</strong>: 주가 예측 모델은 한 번에 예측하지만, 미래 예측 모델은 순차적으로 예측하며 이전 예측값을 활용</li>
                    <li><strong>오차 누적</strong>: 미래 예측 모델은 예측 기간이 길어질수록 오차가 누적되어 정확도가 저하됨</li>
                    <li><strong>검증 어려움</strong>: 미래 예측은 실제값이 없어 정확한 평가가 어려움 (Walk-forward validation으로 간접 검증)</li>
                </ul>

                <h3>모델의 한계</h3>
                <ul>
                    <li><strong>외부 요인 미반영</strong>: 뉴스, 실적 발표, 정책 변화 등은 반영되지 않음</li>
                    <li><strong>급등/급락 예측 어려움</strong>: 예상치 못한 이벤트는 예측 불가</li>
                    <li><strong>다른 지표 의존성</strong>: NASDAQ, KOSPI 등도 미래 값을 추정해야 함</li>
                    <li><strong>장기 예측 정확도 저하</strong>: 예측 기간이 길어질수록 오차 증가</li>
                </ul>

                <h3>개선 방안</h3>
                <ul>
                    <li>뉴스/감성 분석 데이터 추가</li>
                    <li>다른 지표들도 별도 모델로 예측</li>
                    <li>변동성 고려한 예측 구간(신뢰구간) 제공</li>
                    <li>급등/급락 구간에 대한 별도 모델 구축</li>
                </ul>
            </div>

            <!-- 결론 -->
            <div class="section">
                <h2>결론</h2>
                <p>본 프로젝트를 통해 삼성전자 주가 예측 모델을 구축하고, 한 달 후까지의 주가를 예측했습니다. 모델은 테스트 데이터에서 약 <strong>{model_summary['모델_성능']['test_r2'][model_summary['최고_모델']]*100:.1f}%의 설명력</strong>을 보였으며, 평균적으로 약 <strong>{model_summary['모델_성능']['test_rmse'][model_summary['최고_모델']]:.0f}원</strong>의 오차를 보였습니다.</p>
                
                <p>미래 예측은 매우 어려운 작업이며, 특히 급등/급락 구간에서는 예측이 어렵습니다. 따라서 이 예측은 <strong>참고용으로만 사용</strong>하시고, 실제 투자 결정 시에는 다양한 정보를 종합적으로 고려하시기 바랍니다.</p>
            </div>
        </div>
    </div>
</body>
</html>
"""

# HTML 파일 저장
with open('발표자료.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("=" * 80)
print("✅ 발표자료 생성 완료!")
print("=" * 80)
print(f"\n📁 저장 위치: 발표자료.html")
print(f"\n📋 포함된 내용:")
print(f"  1. 데이터 설명")
print(f"  2. 데이터 전처리")
print(f"  3. 데이터 분석")
print(f"  4. 사용한 기법")
print(f"  5. 사용한 모델")
print(f"  6. 모델 성능")
print(f"  7. 예측값")
print(f"  8. 예측값 해석")
print(f"  9. 미래 예측 모델 관련 설명")

