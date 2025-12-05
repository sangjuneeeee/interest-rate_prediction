"""
삼성전자 주가 예측 프로젝트 - 데이터 수집 스크립트
"""

import yfinance as yf
import pandas as pd
from fredapi import Fred
from datetime import datetime, timedelta
import os
import ssl

# SSL 인증서 검증 우회 (macOS 환경에서 발생하는 문제 해결)
ssl._create_default_https_context = ssl._create_unverified_context

# FRED API 키 설정
FRED_API_KEY = '3db1ae5e7b1c7ee1aaecb7e63878c78e'

# 데이터 저장 경로
DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)

# FRED 클라이언트 초기화
fred = Fred(api_key=FRED_API_KEY)

# 데이터 기간 설정
start_date = '2010-01-01'
end_date = datetime.now().strftime('%Y-%m-%d')

print("=" * 80)
print("삼성전자 주가 예측 프로젝트 - 데이터 수집")
print("=" * 80)


def collect_samsung_stock_data():
    """삼성전자 주가 및 거래량 데이터 수집"""
    print("\n📈 삼성전자 주가 데이터 수집 중...")
    try:
        samsung = yf.download('005930.KS', start=start_date,
                              end=end_date, progress=False)
        if not samsung.empty:
            samsung = samsung[['Close', 'Volume']].rename(
                columns={'Close': 'Samsung_Price', 'Volume': 'Samsung_Volume'})
            samsung = samsung.astype(float)
            samsung.to_csv(f'{DATA_DIR}/samsung_stock.csv')
            print(f"✅ 삼성전자 주가 데이터 저장 완료: {len(samsung)}개 행")
            return samsung
        else:
            print("❌ 삼성전자 데이터가 비어 있습니다.")
            return pd.DataFrame()
    except Exception as e:
        print(f"❌ 삼성전자 데이터 수집 실패: {e}")
        return pd.DataFrame()


def collect_samsung_financials():
    """삼성전자 재무제표 데이터 수집 (분기별)"""
    print("\n💰 삼성전자 재무제표 데이터 수집 중...")
    try:
        ticker = yf.Ticker('005930.KS')

        financial_data = {}

        # 분기별 손익계산서
        try:
            print("  - 분기별 손익계산서 수집 중...")
            income_stmt = ticker.quarterly_income_stmt
            if income_stmt is not None and not income_stmt.empty:
                # 주요 지표 추출 (다양한 이름으로 시도)
                key_metrics = [
                    'Total Revenue', 'Revenue', 'Operating Revenue',
                    'Operating Income', 'Operating Profit',
                    'Net Income', 'Net Income Common Stockholders',
                    'Diluted EPS', 'Diluted Average Shares'
                ]

                # 실제 사용 가능한 지표 찾기
                available_metrics = []
                for metric in key_metrics:
                    # 정확히 일치하는 경우
                    if metric in income_stmt.index:
                        available_metrics.append(metric)
                    else:
                        # 부분 일치 검색
                        matching = [
                            idx for idx in income_stmt.index if metric.lower() in str(idx).lower()]
                        if matching:
                            available_metrics.extend(
                                matching[:1])  # 첫 번째 매칭만 사용

                # 중복 제거
                available_metrics = list(dict.fromkeys(available_metrics))

                print(f"    발견된 지표: {len(available_metrics)}개")

                # 일별 인덱스 생성
                daily_index = pd.bdate_range(start=start_date, end=end_date)

                for metric in available_metrics[:5]:  # 상위 5개만 사용
                    try:
                        metric_name = str(metric).replace(
                            ' ', '_').replace('-', '_').replace('/', '_')
                        # 분기별 데이터 추출
                        quarterly_series = income_stmt.loc[metric].copy()

                        # Series를 DataFrame으로 변환 (컬럼이 날짜인 경우)
                        if isinstance(quarterly_series, pd.Series):
                            # 인덱스가 날짜인 경우
                            quarterly_data = quarterly_series.copy()
                            quarterly_data.index = pd.to_datetime(
                                quarterly_data.index)
                        else:
                            # 컬럼이 날짜인 경우 (일반적인 경우)
                            quarterly_data = quarterly_series.copy()
                            quarterly_data = pd.Series(
                                quarterly_data.values, index=pd.to_datetime(quarterly_data.index))

                        quarterly_data = quarterly_data.sort_index(
                            ascending=True)  # 오래된 순
                        quarterly_data = quarterly_data.dropna()  # NaN 제거

                        if len(quarterly_data) == 0:
                            print(f"    ⚠️  {metric}: 유효한 분기 데이터가 없습니다.")
                            continue

                        # 일별 데이터 생성 (reindex + forward fill)
                        # 분기별 데이터를 일별 인덱스로 reindex하고 forward fill
                        daily_data = quarterly_data.reindex(
                            daily_index, method='ffill')

                        # NaN이 아닌 값이 있는 경우만 추가
                        if daily_data.notna().any():
                            financial_data[f'Samsung_{metric_name}'] = daily_data
                            print(
                                f"    ✅ {metric}: {len(quarterly_data)}개 분기, {daily_data.notna().sum()}개 일별 데이터")
                        else:
                            print(f"    ⚠️  {metric}: 일별 데이터가 모두 NaN입니다.")
                    except Exception as e:
                        print(f"    ⚠️  {metric} 처리 실패: {e}")
                        import traceback
                        traceback.print_exc()
                        continue

        except Exception as e:
            print(f"    ⚠️  손익계산서 수집 실패: {e}")
            import traceback
            traceback.print_exc()

        if financial_data:
            financial_df = pd.DataFrame(financial_data)
            financial_df.to_csv(f'{DATA_DIR}/samsung_financials.csv')
            print(f"✅ 재무제표 데이터 저장 완료: {len(financial_df.columns)}개 변수")
            return financial_df
        else:
            print("⚠️  재무제표 데이터를 수집할 수 없습니다.")
            return pd.DataFrame()

    except Exception as e:
        print(f"❌ 재무제표 데이터 수집 실패: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def collect_kospi_data():
    """코스피 지수 데이터 수집"""
    print("\n📊 코스피 지수 데이터 수집 중...")
    try:
        kospi = yf.download('^KS11', start=start_date,
                            end=end_date, progress=False)
        if not kospi.empty:
            kospi = kospi[['Close']].rename(columns={'Close': 'KOSPI'})
            kospi = kospi.astype(float)
            kospi.to_csv(f'{DATA_DIR}/kospi.csv')
            print(f"✅ 코스피 지수 데이터 저장 완료: {len(kospi)}개 행")
            return kospi
        else:
            print("❌ 코스피 데이터가 비어 있습니다.")
            return pd.DataFrame()
    except Exception as e:
        print(f"❌ 코스피 데이터 수집 실패: {e}")
        return pd.DataFrame()


def collect_related_stocks():
    """삼성전자와 관련된 주식 수집"""
    print("\n📊 관련 주식 데이터 수집 중...")

    dataframes = []

    # 한국 반도체 기업
    # SK하이닉스 (000660.KS) - 한국 반도체, 삼성전자와 직접 경쟁/협력
    try:
        print("  - SK하이닉스 (000660.KS) 수집 중...")
        skhynix = yf.download('000660.KS', start=start_date,
                              end=end_date, progress=False)
        if not skhynix.empty:
            if isinstance(skhynix.columns, pd.MultiIndex):
                skhynix.columns = skhynix.columns.droplevel(1)
            skhynix = skhynix[['Close']].rename(columns={'Close': 'SK_Hynix'})
            skhynix = skhynix.astype(float)
            dataframes.append(skhynix)
            print(f"    ✅ SK하이닉스: {len(skhynix)}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  SK하이닉스 수집 실패: {e}")

    # 글로벌 반도체/기술 기업
    # 엔비디아 (NVDA) - 글로벌 반도체 수요 지표, 삼성전자와 협력
    try:
        print("  - 엔비디아 (NVDA) 수집 중...")
        nvda = yf.download('NVDA', start=start_date,
                           end=end_date, progress=False)
        if not nvda.empty:
            if isinstance(nvda.columns, pd.MultiIndex):
                nvda.columns = nvda.columns.droplevel(1)
            nvda = nvda[['Close']].rename(columns={'Close': 'NVIDIA'})
            nvda = nvda.astype(float)
            dataframes.append(nvda)
            print(f"    ✅ 엔비디아: {len(nvda)}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  엔비디아 수집 실패: {e}")

    # 애플 (AAPL) - 삼성전자 주요 고객 (메모리, 디스플레이 공급)
    try:
        print("  - 애플 (AAPL) 수집 중...")
        aapl = yf.download('AAPL', start=start_date,
                           end=end_date, progress=False)
        if not aapl.empty:
            if isinstance(aapl.columns, pd.MultiIndex):
                aapl.columns = aapl.columns.droplevel(1)
            aapl = aapl[['Close']].rename(columns={'Close': 'Apple'})
            aapl = aapl.astype(float)
            dataframes.append(aapl)
            print(f"    ✅ 애플: {len(aapl)}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  애플 수집 실패: {e}")

    # 인텔 (INTC) - 글로벌 반도체 업종 지표
    try:
        print("  - 인텔 (INTC) 수집 중...")
        intc = yf.download('INTC', start=start_date,
                           end=end_date, progress=False)
        if not intc.empty:
            if isinstance(intc.columns, pd.MultiIndex):
                intc.columns = intc.columns.droplevel(1)
            intc = intc[['Close']].rename(columns={'Close': 'Intel'})
            intc = intc.astype(float)
            dataframes.append(intc)
            print(f"    ✅ 인텔: {len(intc)}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  인텔 수집 실패: {e}")

    if dataframes:
        related_df = pd.concat(dataframes, axis=1)
        related_df.to_csv(f'{DATA_DIR}/related_stocks.csv')
        print(
            f"✅ 관련 주식 데이터 저장 완료: {len(related_df)}개 행, {len(related_df.columns)}개 변수")
        return related_df
    else:
        print("⚠️  관련 주식 데이터 수집 실패")
        return pd.DataFrame()


def collect_semiconductor_data():
    """반도체 관련 지표 수집"""
    print("\n💻 반도체 관련 지표 수집 중...")

    dataframes = []

    # SOXX (반도체 ETF)
    try:
        print("  - SOXX (반도체 ETF) 수집 중...")
        soxx = yf.download('SOXX', start=start_date,
                           end=end_date, progress=False)
        if not soxx.empty:
            soxx = soxx[['Close']].rename(columns={'Close': 'SOXX'})
            soxx = soxx.astype(float)
            dataframes.append(soxx)
            print(f"    ✅ SOXX: {len(soxx)}개 데이터 포인트")
    except Exception as e:
        print(f"    ❌ SOXX 수집 실패: {e}")

    # SMH (반도체 ETF)
    try:
        print("  - SMH (반도체 ETF) 수집 중...")
        smh = yf.download('SMH', start=start_date,
                          end=end_date, progress=False)
        if not smh.empty:
            smh = smh[['Close']].rename(columns={'Close': 'SMH'})
            smh = smh.astype(float)
            dataframes.append(smh)
            print(f"    ✅ SMH: {len(smh)}개 데이터 포인트")
    except Exception as e:
        print(f"    ❌ SMH 수집 실패: {e}")

    # 나스닥 지수 (글로벌 기술주 참고 지표)
    try:
        print("  - 나스닥 지수 수집 중...")
        nasdaq = yf.download('^IXIC', start=start_date,
                             end=end_date, progress=False)
        if not nasdaq.empty:
            nasdaq = nasdaq[['Close']].rename(columns={'Close': 'NASDAQ'})
            nasdaq = nasdaq.astype(float)
            dataframes.append(nasdaq)
            print(f"    ✅ NASDAQ: {len(nasdaq)}개 데이터 포인트")
    except Exception as e:
        print(f"    ❌ NASDAQ 수집 실패: {e}")

    # 코스닥 지수 (한국 기술주 지표)
    try:
        print("  - 코스닥 지수 수집 중...")
        kosdaq = yf.download('^KQ11', start=start_date,
                             end=end_date, progress=False)
        if not kosdaq.empty:
            kosdaq = kosdaq[['Close']].rename(columns={'Close': 'KOSDAQ'})
            kosdaq = kosdaq.astype(float)
            dataframes.append(kosdaq)
            print(f"    ✅ KOSDAQ: {len(kosdaq)}개 데이터 포인트")
    except Exception as e:
        print(f"    ❌ KOSDAQ 수집 실패: {e}")

    if dataframes:
        semiconductor_df = pd.concat(dataframes, axis=1)
        semiconductor_df.to_csv(f'{DATA_DIR}/semiconductor_data.csv')
        print(
            f"✅ 반도체 데이터 저장 완료: {len(semiconductor_df)}개 행, {len(semiconductor_df.columns)}개 변수")
        return semiconductor_df
    else:
        print("⚠️  반도체 데이터 수집 실패")
        return pd.DataFrame()


def collect_exchange_rate():
    """환율 데이터 수집 (원/달러)"""
    print("\n💱 환율 데이터 수집 중...")
    try:
        krw = yf.download('KRW=X', start=start_date,
                          end=end_date, progress=False)
        if not krw.empty:
            krw = krw[['Close']].rename(columns={'Close': 'KRW_USD'})
            krw = krw.astype(float)
            krw.to_csv(f'{DATA_DIR}/exchange_rate.csv')
            print(f"✅ 환율 데이터 저장 완료: {len(krw)}개 행")
            return krw
        else:
            print("❌ 환율 데이터가 비어 있습니다.")
            return pd.DataFrame()
    except Exception as e:
        print(f"❌ 환율 데이터 수집 실패: {e}")
        return pd.DataFrame()


def collect_market_indicators():
    """시장 지표 수집 (한국 우선, 미국 보조)"""
    print("\n📊 시장 지표 수집 중...")

    dataframes = []

    # 한국 변동성 지수 계산 (코스피 지수의 변동성)
    # VKOSPI는 Yahoo Finance에서 제공하지 않으므로 코스피 지수의 변동성을 계산
    try:
        print("  - 한국 변동성 지수 계산 중 (코스피 지수 기반)...")
        kospi = pd.read_csv(f'{DATA_DIR}/kospi.csv',
                            index_col=0, parse_dates=True)
        if not kospi.empty:
            # 숫자형으로 변환
            kospi['KOSPI'] = pd.to_numeric(kospi['KOSPI'], errors='coerce')
            # 코스피 지수의 일일 수익률 계산
            kospi_returns = kospi['KOSPI'].pct_change()
            # 30일 롤링 표준편차를 변동성 지수로 사용
            kospi_volatility = kospi_returns.rolling(window=30).std() * 100
            kospi_volatility = kospi_volatility.to_frame(name='KR_Volatility')
            kospi_volatility = kospi_volatility.astype(float)
            dataframes.append(kospi_volatility)
            print(
                f"    ✅ KR_Volatility (한국 변동성): {len(kospi_volatility.dropna())}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  한국 변동성 계산 실패: {e}")
        import traceback
        traceback.print_exc()

    # VIX (미국 변동성 지수 - 보조 지표)
    try:
        print("  - VIX (미국 변동성 지수, 보조 지표) 수집 중...")
        vix = yf.download('^VIX', start=start_date,
                          end=end_date, progress=False)
        if not vix.empty:
            # MultiIndex 처리
            if isinstance(vix.columns, pd.MultiIndex):
                vix.columns = vix.columns.droplevel(1)
            vix = vix[['Close']].rename(columns={'Close': 'VIX'})
            vix = vix.astype(float)
            dataframes.append(vix)
            print(f"    ✅ VIX (보조 지표): {len(vix)}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  VIX 수집 실패: {e}")

    # DXY (달러 지수 - 보조 지표, 환율과 관련)
    try:
        print("  - DXY (달러 지수, 보조 지표) 수집 중...")
        dxy = yf.download('DX-Y.NYB', start=start_date,
                          end=end_date, progress=False)
        if dxy.empty:
            dxy = yf.download('UUP', start=start_date,
                              end=end_date, progress=False)
        if not dxy.empty:
            # MultiIndex 처리
            if isinstance(dxy.columns, pd.MultiIndex):
                dxy.columns = dxy.columns.droplevel(1)
            dxy = dxy[['Close']].rename(columns={'Close': 'DXY'})
            dxy = dxy.astype(float)
            dataframes.append(dxy)
            print(f"    ✅ DXY (보조 지표): {len(dxy)}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  DXY 수집 실패: {e}")

    # 금값 (글로벌 안전자산 - 참고 지표)
    try:
        print("  - Gold (금값, 참고 지표) 수집 중...")
        gold = yf.download('GC=F', start=start_date,
                           end=end_date, progress=False)
        if not gold.empty:
            # MultiIndex 처리
            if isinstance(gold.columns, pd.MultiIndex):
                gold.columns = gold.columns.droplevel(1)
            gold = gold[['Close']].rename(columns={'Close': 'Gold'})
            gold = gold.astype(float)
            dataframes.append(gold)
            print(f"    ✅ Gold (참고 지표): {len(gold)}개 데이터 포인트")
    except Exception as e:
        print(f"    ⚠️  Gold 수집 실패: {e}")

    if dataframes:
        market_df = pd.concat(dataframes, axis=1)
        # MultiIndex 컬럼을 단일 컬럼으로 변환
        if isinstance(market_df.columns, pd.MultiIndex):
            market_df.columns = [col[0] if isinstance(
                col, tuple) else col for col in market_df.columns]
        market_df.to_csv(f'{DATA_DIR}/market_indicators.csv')
        print(
            f"✅ 시장 지표 저장 완료: {len(market_df)}개 행, {len(market_df.columns)}개 변수")
        return market_df
    else:
        print("⚠️  시장 지표 수집 실패")
        return pd.DataFrame()


def collect_interest_rates():
    """금리 데이터 수집 (한국 우선, 미국 보조)"""
    print("\n💰 금리 데이터 수집 중...")

    # FRED 시리즈 ID 매핑
    # 한국 금리는 FRED에서 직접 제공하지 않지만, 한국은행 기준금리를 시도
    print("  ⚠️  한국 기준금리는 FRED/Yahoo Finance에서 직접 제공하지 않습니다.")
    print("  → 미국 금리를 수집하고, 한국 금리는 별도 소스 필요 (또는 제외)")

    fred_series = {
        'FEDFUNDS': 'US_Fed_Rate',  # 미국 연준 기준금리 (보조 지표)
        'DGS10': 'US_10Y_Treasury',  # 미국 10년 국채 수익률 (보조 지표)
        'DGS2': 'US_2Y_Treasury',  # 미국 2년 국채 수익률 (보조 지표)
    }

    fred_data = {}

    for series_id, name in fred_series.items():
        try:
            print(f"  - {name} 수집 중...")
            data = fred.get_series(series_id, observation_start=start_date)
            data.name = name
            fred_data[name] = data
            print(f"    ✅ {name}: {len(data)}개 데이터 포인트")
        except Exception as e:
            print(f"    ❌ {name} 수집 실패: {e}")

    if fred_data:
        fred_df = pd.DataFrame(fred_data)
        fred_df.to_csv(f'{DATA_DIR}/interest_rates.csv')
        print(f"✅ 금리 데이터 저장 완료: {len(fred_df)}개 행")
        return fred_df
    else:
        print("⚠️  금리 데이터 수집 실패")
        return pd.DataFrame()


def merge_all_data():
    """모든 데이터 병합"""
    print("\n🔄 데이터 병합 중...")

    data_list = []

    # 각 데이터 파일 로드
    files_to_load = {
        'samsung_stock.csv': None,
        'samsung_financials.csv': None,  # 재무제표 추가
        'kospi.csv': None,
        'related_stocks.csv': None,  # 관련 주식 추가
        'semiconductor_data.csv': None,
        'exchange_rate.csv': None,
        'market_indicators.csv': None,
        'interest_rates.csv': None,
    }

    for filename in files_to_load:
        filepath = f'{DATA_DIR}/{filename}'
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath, index_col=0, parse_dates=True)
                df.index = pd.to_datetime(df.index, errors='coerce')
                data_list.append(df)
                print(f"  ✅ {filename} 로드 완료")
            except Exception as e:
                print(f"  ⚠️  {filename} 로드 실패: {e}")

    if data_list:
        # 인덱스 중복 제거 및 정리
        for i, df in enumerate(data_list):
            # 중복 인덱스 제거 (첫 번째 값 유지)
            if df.index.duplicated().any():
                df = df[~df.index.duplicated(keep='first')]
            # 인덱스를 날짜로 변환
            df.index = pd.to_datetime(df.index, errors='coerce')
            # 유효한 날짜만 유지
            df = df[df.index.notna()]
            data_list[i] = df

        # 모든 데이터 병합
        merged_data = pd.concat(data_list, axis=1, join='outer')

        # 결측치 처리 (forward fill)
        merged_data = merged_data.ffill().bfill()

        # 숫자형으로 변환
        for col in merged_data.columns:
            merged_data[col] = pd.to_numeric(merged_data[col], errors='coerce')

        # 날짜순 정렬 및 2010년 이후 데이터만 필터링
        merged_data = merged_data.sort_index()
        merged_data = merged_data[merged_data.index >= '2010-01-01']

        # 최종 데이터 저장
        merged_data.to_csv(f'{DATA_DIR}/merged_data.csv')
        print(
            f"✅ 병합 완료: {len(merged_data)}개 행, {len(merged_data.columns)}개 변수")
        print(f"\n📋 데이터 컬럼:")
        for col in merged_data.columns:
            print(f"  - {col}")

        return merged_data
    else:
        print("❌ 병합할 데이터가 없습니다.")
        return pd.DataFrame()


def main():
    """메인 실행 함수"""
    print("=" * 80)
    print("삼성전자 주가 예측 프로젝트 - 데이터 수집 시작")
    print("=" * 80)

    try:
        # 데이터 수집
        collect_samsung_stock_data()
        collect_samsung_financials()  # 재무제표 추가
        collect_kospi_data()
        collect_related_stocks()  # 관련 주식 추가
        collect_semiconductor_data()
        collect_exchange_rate()
        collect_market_indicators()
        collect_interest_rates()

        # 데이터 병합
        merged_data = merge_all_data()

        print("\n" + "=" * 80)
        print("✅ 모든 데이터 수집 완료!")
        print("=" * 80)
        print(f"\n📁 저장 위치: {DATA_DIR}/")
        print(f"  - samsung_stock.csv")
        print(f"  - samsung_financials.csv (재무제표)")
        print(f"  - kospi.csv")
        print(f"  - related_stocks.csv (관련 주식)")
        print(f"  - semiconductor_data.csv")
        print(f"  - exchange_rate.csv")
        print(f"  - market_indicators.csv")
        print(f"  - interest_rates.csv")
        print(f"  - merged_data.csv (최종 병합 데이터)")

        # 데이터 기본 정보 출력
        if not merged_data.empty:
            print("\n📊 데이터 기본 정보:")
            print(merged_data.info())
            print("\n📈 데이터 미리보기:")
            print(merged_data.head())

    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
