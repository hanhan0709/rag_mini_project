# -*- coding: utf-8 -*-

import os
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, Tool, initialize_agent, AgentType
from langchain_google_community import GoogleSearchAPIWrapper
import requests
import json
import warnings
warnings.filterwarnings('ignore')

# .env 파일에서 환경 변수 로드
load_dotenv()

# API 설정
ALPHA_VANTAGE_API_KEY = os.getenv('ALPHA_VANTAGE_API_KEY')
FRED_API_KEY = os.getenv('FRED_API_KEY')

def initialize_llm():
    """LLM 모델을 초기화합니다."""
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.1)
    print("✅ LLM 모델이 초기화되었습니다.")
    return llm

def create_real_time_stock_data_tool():
    """실시간 주식 데이터를 수집하는 도구"""
    
    def get_comprehensive_stock_data(query):
        """포괄적인 주식 데이터를 실시간으로 수집"""
        try:
            # 주식 심볼 추출
            import re
            symbols = []
            query_upper = query.upper()
            
            # 한국 주식 (6자리 숫자)
            korean_stocks = re.findall(r'\b\d{6}\b', query)
            symbols.extend([code + '.KS' for code in korean_stocks])
            
            # 미국 주식
            us_stocks = re.findall(r'\b[A-Z]{1,5}\b', query_upper)
            symbols.extend([s for s in us_stocks if len(s) <= 5])
            
            if not symbols:
                return "❌ 주식 심볼을 찾을 수 없습니다. (예: AAPL, 005930, TSLA)"
            
            symbol = symbols[0]
            stock = yf.Ticker(symbol)
            
            # 기본 정보
            info = stock.info
            hist = stock.history(period="1y")  # 1년 데이터
            
            if hist.empty:
                return f"❌ {symbol} 데이터를 가져올 수 없습니다."
            
            # 현재 주가 정보
            current_price = hist['Close'][-1]
            prev_price = hist['Close'][-2] if len(hist) > 1 else current_price
            change = current_price - prev_price
            change_pct = (change / prev_price) * 100
            
            # 52주 최고/최저
            week_52_high = hist['High'].max()
            week_52_low = hist['Low'].min()
            
            # 평균 거래량 (최근 30일)
            avg_volume = hist['Volume'][-30:].mean()
            
            # 안전한 포맷팅 함수들
            def safe_format_number(value, decimal_places=2):
                if isinstance(value, (int, float)) and not pd.isna(value):
                    if decimal_places == 0:
                        return f"{value:,.0f}"
                    else:
                        return f"{value:,.{decimal_places}f}"
                return "N/A"
            
            def safe_format_currency(value):
                if isinstance(value, (int, float)) and not pd.isna(value):
                    return f"${value:,.0f}"
                return "N/A"
            
            def safe_format_percentage(value, multiplier=1):
                if isinstance(value, (int, float)) and not pd.isna(value):
                    return f"{value * multiplier:.2f}%"
                return "N/A"
            
            # 데이터 추출 및 안전한 변환
            market_cap = info.get('marketCap')
            employees = info.get('fullTimeEmployees')
            dividend_yield = info.get('dividendYield', 0)
            
            result = f"""
📊 {info.get('longName', symbol)} ({symbol}) - 실시간 데이터

💰 주가 정보:
- 현재가: ${current_price:.2f}
- 전일 대비: {change:+.2f} ({change_pct:+.2f}%)
- 52주 최고: ${week_52_high:.2f}
- 52주 최저: ${week_52_low:.2f}
- 52주 대비 위치: {((current_price - week_52_low) / (week_52_high - week_52_low) * 100):.1f}%

📈 거래 정보:
- 오늘 거래량: {hist['Volume'][-1]:,.0f}
- 평균 거래량 (30일): {avg_volume:,.0f}
- 거래량 비율: {hist['Volume'][-1] / avg_volume:.1f}x

🏢 기업 정보:
- 시가총액: {safe_format_currency(market_cap)}
- 섹터: {info.get('sector', 'N/A')}
- 산업: {info.get('industry', 'N/A')}
- 직원 수: {safe_format_number(employees, 0)}

💼 밸류에이션:
- PER: {safe_format_number(info.get('trailingPE'))}
- PBR: {safe_format_number(info.get('priceToBook'))}
- PSR: {safe_format_number(info.get('priceToSalesTrailing12Months'))}
- 배당 수익률: {safe_format_percentage(dividend_yield, 100)}

📊 재무 건전성:
- ROE: {safe_format_percentage(info.get('returnOnEquity'))}
- ROA: {safe_format_percentage(info.get('returnOnAssets'))}
- 부채비율: {safe_format_number(info.get('debtToEquity'))}
- 유동비율: {safe_format_number(info.get('currentRatio'))}
            """
            
            return result
            
        except Exception as e:
            return f"❌ 데이터 수집 중 오류: {e}"
    
    return Tool(
        name="Real_Time_Stock_Data",
        func=get_comprehensive_stock_data,
        description="""실시간 주식 데이터를 종합적으로 수집합니다.
이 도구는 다음 정보를 제공합니다:
- 실시간 주가 및 변동률
- 거래량 및 52주 최고/최저가
- 기업의 기본 정보 (시가총액, 섹터, 직원 수)
- 밸류에이션 지표 (PER, PBR, PSR, 배당수익률)
- 재무 건전성 지표 (ROE, ROA, 부채비율)
입력: 주식 심볼 또는 종목코드"""
    )

def create_financial_statements_tool():
    """실제 재무제표 데이터를 가져오는 도구"""
    
    def get_financial_statements(query):
        """재무제표 데이터를 실시간으로 수집"""
        try:
            import re
            symbols = []
            query_upper = query.upper()
            korean_stocks = re.findall(r'\b\d{6}\b', query)
            symbols.extend([code + '.KS' for code in korean_stocks])
            us_stocks = re.findall(r'\b[A-Z]{1,5}\b', query_upper)
            symbols.extend([s for s in us_stocks if len(s) <= 5])
            
            if not symbols:
                return "❌ 주식 심볼을 찾을 수 없습니다."
            
            symbol = symbols[0]
            stock = yf.Ticker(symbol)
            
            # 재무제표 데이터
            income_stmt = stock.income_stmt
            balance_sheet = stock.balance_sheet
            cash_flow = stock.cashflow
            
            if income_stmt.empty:
                return f"❌ {symbol}의 재무제표 데이터가 없습니다."
            
            # 최신 연도 데이터 (첫 번째 컬럼)
            latest_year = income_stmt.columns[0]
            
            # 안전한 데이터 추출 함수
            def safe_get_value(df, key, column):
                try:
                    if key in df.index:
                        value = df.loc[key, column]
                        return float(value) if pd.notna(value) else 0
                    return 0
                except:
                    return 0
            
            # 손익계산서 주요 항목
            revenue = safe_get_value(income_stmt, 'Total Revenue', latest_year)
            gross_profit = safe_get_value(income_stmt, 'Gross Profit', latest_year)
            operating_income = safe_get_value(income_stmt, 'Operating Income', latest_year)
            net_income = safe_get_value(income_stmt, 'Net Income', latest_year)
            
            # 대차대조표 주요 항목
            total_assets = safe_get_value(balance_sheet, 'Total Assets', latest_year)
            total_debt = safe_get_value(balance_sheet, 'Total Debt', latest_year)
            shareholders_equity = safe_get_value(balance_sheet, 'Stockholders Equity', latest_year)
            
            # 현금흐름표
            operating_cf = safe_get_value(cash_flow, 'Operating Cash Flow', latest_year)
            investing_cf = safe_get_value(cash_flow, 'Investing Cash Flow', latest_year)
            financing_cf = safe_get_value(cash_flow, 'Financing Cash Flow', latest_year)
            
            # 성장률 계산 (전년 대비)
            if len(income_stmt.columns) > 1:
                prev_year = income_stmt.columns[1]
                prev_revenue = safe_get_value(income_stmt, 'Total Revenue', prev_year)
                revenue_growth = ((revenue - prev_revenue) / prev_revenue * 100) if prev_revenue != 0 else 0
            else:
                revenue_growth = 0
            
            # 재무 비율 계산
            gross_margin = (gross_profit / revenue * 100) if revenue != 0 else 0
            operating_margin = (operating_income / revenue * 100) if revenue != 0 else 0
            net_margin = (net_income / revenue * 100) if revenue != 0 else 0
            roe = (net_income / shareholders_equity * 100) if shareholders_equity != 0 else 0
            debt_ratio = (total_debt / total_assets * 100) if total_assets != 0 else 0
            
            # 안전한 포맷팅 함수
            def format_large_number(value):
                if abs(value) >= 1e12:
                    return f"${value/1e12:.1f}T"
                elif abs(value) >= 1e9:
                    return f"${value/1e9:.1f}B"
                elif abs(value) >= 1e6:
                    return f"${value/1e6:.1f}M"
                else:
                    return f"${value:,.0f}"
            
            result = f"""
📋 {symbol} 재무제표 분석 ({latest_year.strftime('%Y')})

💰 손익계산서:
- 매출액: {format_large_number(revenue)}
- 매출총이익: {format_large_number(gross_profit)}
- 영업이익: {format_large_number(operating_income)}
- 당기순이익: {format_large_number(net_income)}
- 매출 성장률: {revenue_growth:+.1f}%

📊 수익성 지표:
- 매출총이익률: {gross_margin:.1f}%
- 영업이익률: {operating_margin:.1f}%
- 순이익률: {net_margin:.1f}%
- ROE: {roe:.1f}%

🏦 재무상태:
- 총자산: {format_large_number(total_assets)}
- 총부채: {format_large_number(total_debt)}
- 자본총계: {format_large_number(shareholders_equity)}
- 부채비율: {debt_ratio:.1f}%

💸 현금흐름:
- 영업활동 현금흐름: {format_large_number(operating_cf)}
- 투자활동 현금흐름: {format_large_number(investing_cf)}
- 재무활동 현금흐름: {format_large_number(financing_cf)}

💡 재무 건전성 종합 평가:
{"🟢 양호" if net_margin > 10 and debt_ratio < 50 and operating_cf > 0 
 else "🟡 보통" if net_margin > 5 and debt_ratio < 70 
 else "🔴 주의"}
            """
            
            return result
            
        except Exception as e:
            return f"❌ 재무제표 분석 중 오류: {e}"
    
    return Tool(
        name="Financial_Statements",
        func=get_financial_statements,
        description="""실제 재무제표 데이터를 분석합니다.
이 도구는 다음 정보를 제공합니다:
- 손익계산서: 매출, 영업이익, 순이익, 성장률
- 대차대조표: 자산, 부채, 자본, 부채비율
- 현금흐름표: 영업/투자/재무 활동 현금흐름
- 수익성 지표: 각종 이익률, ROE
- 재무 건전성 종합 평가
입력: 분석할 주식 심볼"""
    )

def create_market_comparison_tool():
    """시장/섹터 비교 분석 도구"""
    
    def market_comparison(query):
        """시장 및 섹터와 비교 분석"""
        try:
            import re
            symbols = []
            query_upper = query.upper()
            korean_stocks = re.findall(r'\b\d{6}\b', query)
            symbols.extend([code + '.KS' for code in korean_stocks])
            us_stocks = re.findall(r'\b[A-Z]{1,5}\b', query_upper)
            symbols.extend([s for s in us_stocks if len(s) <= 5])
            
            if not symbols:
                return "❌ 비교할 주식 심볼을 찾을 수 없습니다."
            
            symbol = symbols[0]
            stock = yf.Ticker(symbol)
            info = stock.info
            
            # 개별 주식 성과
            hist_stock = stock.history(period="1y")
            stock_return = ((hist_stock['Close'][-1] / hist_stock['Close'][0]) - 1) * 100
            
            # 시장 지수와 비교 (S&P 500)
            sp500 = yf.Ticker("^GSPC")
            hist_sp500 = sp500.history(period="1y")
            sp500_return = ((hist_sp500['Close'][-1] / hist_sp500['Close'][0]) - 1) * 100
            
            # 나스닥과 비교
            nasdaq = yf.Ticker("^IXIC")
            hist_nasdaq = nasdaq.history(period="1y")
            nasdaq_return = ((hist_nasdaq['Close'][-1] / hist_nasdaq['Close'][0]) - 1) * 100
            
            # 섹터 ETF와 비교 (주요 섹터들)
            sector_etfs = {
                'Technology': 'XLK',
                'Healthcare': 'XLV',
                'Financial': 'XLF',
                'Consumer Discretionary': 'XLY',
                'Industrial': 'XLI',
                'Energy': 'XLE'
            }
            
            sector_returns = {}
            for sector_name, etf_symbol in sector_etfs.items():
                try:
                    etf = yf.Ticker(etf_symbol)
                    hist_etf = etf.history(period="1y")
                    if not hist_etf.empty:
                        etf_return = ((hist_etf['Close'][-1] / hist_etf['Close'][0]) - 1) * 100
                        sector_returns[sector_name] = etf_return
                except:
                    continue
            
            # 베타 계산 (S&P 500 대비)
            if len(hist_stock) > 20 and len(hist_sp500) > 20:
                stock_returns = hist_stock['Close'].pct_change().dropna()
                market_returns = hist_sp500['Close'].pct_change().dropna()
                
                # 공통 기간 맞춤
                common_dates = stock_returns.index.intersection(market_returns.index)
                if len(common_dates) > 20:
                    beta = np.cov(stock_returns[common_dates], market_returns[common_dates])[0,1] / np.var(market_returns[common_dates])
                else:
                    beta = "N/A"
            else:
                beta = "N/A"
            
            result = f"""
📊 {symbol} 시장 비교 분석 (1년 기준)

🎯 개별 주식 성과:
- {symbol} 수익률: {stock_return:+.1f}%
- 베타 (시장 대비 변동성): {beta if isinstance(beta, str) else f"{beta:.2f}"}

📈 주요 지수 대비:
- S&P 500: {sp500_return:+.1f}% (차이: {stock_return - sp500_return:+.1f}%p)
- NASDAQ: {nasdaq_return:+.1f}% (차이: {stock_return - nasdaq_return:+.1f}%p)

🏭 섹터별 비교:
"""
            
            for sector, return_rate in sector_returns.items():
                diff = stock_return - return_rate
                result += f"- {sector}: {return_rate:+.1f}% (차이: {diff:+.1f}%p)\n"
            
            # 종합 평가
            outperform_count = sum(1 for r in [sp500_return, nasdaq_return] + list(sector_returns.values()) if stock_return > r)
            total_count = 2 + len(sector_returns)
            
            result += f"""
💡 상대적 성과 평가:
- 시장/섹터 대비 우수한 비율: {outperform_count}/{total_count} ({outperform_count/total_count*100:.0f}%)
- 종합 평가: {"🟢 시장 대비 우수" if outperform_count/total_count > 0.6 
                else "🟡 시장 평균 수준" if outperform_count/total_count > 0.4 
                else "🔴 시장 대비 부진"}

📊 투자 위험도:
{"🔴 고위험 (베타 > 1.5)" if isinstance(beta, float) and beta > 1.5
 else "🟡 중위험 (베타 1.0~1.5)" if isinstance(beta, float) and beta > 1.0
 else "🟢 저위험 (베타 < 1.0)" if isinstance(beta, float)
 else "❓ 위험도 측정 불가"}
            """
            
            return result
            
        except Exception as e:
            return f"❌ 시장 비교 분석 중 오류: {e}"
    
    return Tool(
        name="Market_Comparison",
        func=market_comparison,
        description="""주식을 시장 지수 및 섹터와 비교 분석합니다.
이 도구는 다음 정보를 제공합니다:
- S&P 500, NASDAQ 대비 상대적 성과
- 주요 섹터별 비교 분석
- 베타(변동성) 계산
- 투자 위험도 평가
- 상대적 성과 종합 평가
입력: 비교 분석할 주식 심볼"""
    )

def create_economic_indicators_tool():
    """경제 지표 분석 도구"""
    
    def get_economic_indicators(query):
        """주요 경제 지표를 수집하고 분석"""
        try:
            # 주요 경제 지표들을 yfinance로 수집
            indicators = {
                '^TNX': '10년 국채 수익률',
                '^VIX': 'VIX 공포지수',
                'DX-Y.NYB': '달러 지수',
                'GC=F': '금 선물',
                'CL=F': 'WTI 원유'
            }
            
            results = {}
            for symbol, name in indicators.items():
                try:
                    ticker = yf.Ticker(symbol)
                    hist = ticker.history(period="1mo")
                    if not hist.empty:
                        current = hist['Close'][-1]
                        prev = hist['Close'][-2] if len(hist) > 1 else current
                        change = ((current - prev) / prev) * 100
                        results[name] = {'current': current, 'change': change}
                except:
                    continue
            
            # 달러 지수와 원/달러 환율
            try:
                krw_usd = yf.Ticker('USDKRW=X')
                krw_hist = krw_usd.history(period="1mo")
                if not krw_hist.empty:
                    usd_krw_rate = krw_hist['Close'][-1]
                    usd_krw_change = ((krw_hist['Close'][-1] / krw_hist['Close'][-2] - 1) * 100) if len(krw_hist) > 1 else 0
                else:
                    usd_krw_rate = 0
                    usd_krw_change = 0
            except:
                usd_krw_rate = 0
                usd_krw_change = 0
            
            # 안전한 포맷팅 함수
            def safe_indicator_format(indicator_name, value=None, change=None):
                if indicator_name in results and results[indicator_name]:
                    val = results[indicator_name].get('current', 'N/A')
                    chg = results[indicator_name].get('change', 0)
                    if isinstance(val, (int, float)) and isinstance(chg, (int, float)):
                        return f"{val:.2f} ({chg:+.2f}%)"
                    else:
                        return "N/A"
                return "N/A"
            
            # VIX 특별 처리
            vix_current = results.get('VIX 공포지수', {}).get('current', 30)
            vix_interpretation = ("🟢 안정" if vix_current < 20 
                                  else "🟡 보통" if vix_current < 30 
                                  else "🔴 공포") if isinstance(vix_current, (int, float)) else "❓ 측정불가"
            
            result = f"""
🌍 주요 경제 지표 현황

💰 금리 및 채권:
- 미국 10년 국채 수익률: {safe_indicator_format('10년 국채 수익률')}

📊 시장 심리:
- VIX 공포지수: {safe_indicator_format('VIX 공포지수')}
- 해석: {vix_interpretation}

💵 환율 및 통화:
- 달러 지수: {safe_indicator_format('달러 지수')}
- 원/달러 환율: {usd_krw_rate:.0f}원 ({usd_krw_change:+.2f}%) {'' if usd_krw_rate > 0 else '(데이터 없음)'}

🏗️ 원자재:
- 금 가격: ${results.get('금 선물', {}).get('current', 0):.2f} ({results.get('금 선물', {}).get('change', 0):+.2f}%) {'' if results.get('금 선물', {}).get('current', 0) > 0 else '(데이터 없음)'}
- WTI 원유: ${results.get('WTI 원유', {}).get('current', 0):.2f} ({results.get('WTI 원유', {}).get('change', 0):+.2f}%) {'' if results.get('WTI 원유', {}).get('current', 0) > 0 else '(데이터 없음)'}

💡 투자 환경 분석:
- 금리 환경: {"🔴 고금리" if results.get('10년 국채 수익률', {}).get('current', 0) > 4.5
              else "🟡 중간금리" if results.get('10년 국채 수익률', {}).get('current', 0) > 3.0
              else "🟢 저금리" if results.get('10년 국채 수익률', {}).get('current', 0) > 0
              else "❓ 금리 측정불가"}
- 달러 강도: {"🔴 달러 강세" if results.get('달러 지수', {}).get('current', 100) > 105
              else "🟡 달러 보통" if results.get('달러 지수', {}).get('current', 100) > 95
              else "🟢 달러 약세" if results.get('달러 지수', {}).get('current', 100) > 0
              else "❓ 달러 측정불가"}
- 인플레이션 압력: {"🔴 높음" if results.get('금 선물', {}).get('change', 0) > 2 and results.get('WTI 원유', {}).get('change', 0) > 3
                    else "🟡 보통" if results.get('금 선물', {}).get('change', 0) > 0 or results.get('WTI 원유', {}).get('change', 0) > 0
                    else "🟢 낮음" if results.get('금 선물', {}).get('change', 0) <= 0 and results.get('WTI 원유', {}).get('change', 0) <= 0
                    else "❓ 측정불가"}
            """
            
            return result
            
        except Exception as e:
            return f"❌ 경제 지표 수집 중 오류: {e}"
    
    return Tool(
        name="Economic_Indicators",
        func=get_economic_indicators,
        description="""주요 경제 지표를 실시간으로 수집하고 분석합니다.
이 도구는 다음 정보를 제공합니다:
- 미국 10년 국채 수익률 (금리 환경)
- VIX 공포지수 (시장 심리)
- 달러 지수 및 원/달러 환율
- 금, 원유 가격 (인플레이션 지표)
- 투자 환경 종합 분석
입력: 경제 지표 분석 요청"""
    )

def create_analyst_recommendations_tool():
    """분석가 의견 및 목표가 정보 도구"""
    
    def get_analyst_data(query):
        """분석가 의견과 목표가 정보를 수집"""
        try:
            import re
            symbols = []
            query_upper = query.upper()
            korean_stocks = re.findall(r'\b\d{6}\b', query)
            symbols.extend([code + '.KS' for code in korean_stocks])
            us_stocks = re.findall(r'\b[A-Z]{1,5}\b', query_upper)
            symbols.extend([s for s in us_stocks if len(s) <= 5])
            
            if not symbols:
                return "❌ 주식 심볼을 찾을 수 없습니다."
            
            symbol = symbols[0]
            stock = yf.Ticker(symbol)
            info = stock.info
            
            # 현재가
            current_price = info.get('currentPrice', info.get('previousClose', 0))
            
            # 분석가 의견 정보
            target_high = info.get('targetHighPrice', 0)
            target_low = info.get('targetLowPrice', 0)
            target_mean = info.get('targetMeanPrice', 0)
            recommendation = info.get('recommendationMean', 0)
            num_analysts = info.get('numberOfAnalystOpinions', 0)
            
            # 52주 실적 분석
            week_52_high = info.get('fiftyTwoWeekHigh', 0)
            week_52_low = info.get('fiftyTwoWeekLow', 0)
            
            # 안전한 포맷팅
            def safe_price_format(price):
                return f"${price:.2f}" if isinstance(price, (int, float)) and price > 0 else "N/A"
            
            def safe_percent_format(value):
                return f"{value:+.1f}%" if isinstance(value, (int, float)) else "N/A"
            
            # 추천 등급 해석
            rec_mapping = {
                1.0: "강력 매수", 1.5: "매수", 2.0: "매수", 2.5: "보유", 
                3.0: "보유", 3.5: "매도", 4.0: "매도", 4.5: "강력 매도", 5.0: "강력 매도"
            }
            
            rec_text = "정보 없음"
            if recommendation > 0:
                for score, text in rec_mapping.items():
                    if recommendation <= score:
                        rec_text = text
                        break
            
            # 목표가 대비 상승 여력
            upside_potential = ((target_mean - current_price) / current_price * 100) if target_mean > 0 and current_price > 0 else 0
            
            # 52주 대비 계산
            high_diff = ((current_price - week_52_high) / week_52_high * 100) if week_52_high > 0 else 0
            low_diff = ((current_price - week_52_low) / week_52_low * 100) if week_52_low > 0 else 0
            
            result = f"""
🎯 {symbol} 분석가 의견 및 목표가

👥 분석가 커버리지:
- 분석가 수: {num_analysts}명
- 종합 추천: {rec_text} ({recommendation:.1f}/5.0)

💰 목표가 분석:
- 평균 목표가: {safe_price_format(target_mean)}
- 최고 목표가: {safe_price_format(target_high)}
- 최저 목표가: {safe_price_format(target_low)}
- 현재가: {safe_price_format(current_price)}

📈 투자 전망:
- 목표가 대비 상승여력: {safe_percent_format(upside_potential)}
- 52주 최고가 대비: {safe_percent_format(high_diff)}
- 52주 최저가 대비: {safe_percent_format(low_diff)}

💡 투자 의견:
{"🟢 매수 우위" if recommendation <= 2.0 and upside_potential > 10
 else "🟡 신중한 접근" if recommendation <= 3.0 and upside_potential > 0
 else "🔴 부정적 전망" if recommendation > 3.5 or upside_potential < -10
 else "⚖️ 중립적 관망"}

📊 신뢰도:
{"🟢 높음" if num_analysts >= 10 else "🟡 보통" if num_analysts >= 5 else "🔴 낮음"}
({num_analysts}명의 분석가가 커버)
            """
            
            return result
            
        except Exception as e:
            return f"❌ 분석가 의견 수집 중 오류: {e}"
    
    return Tool(
        name="Analyst_Recommendations",
        func=get_analyst_data,
        description="""분석가들의 투자 의견과 목표가 정보를 제공합니다.
이 도구는 다음 정보를 제공합니다:
- 분석가 추천 등급 (강력매수~강력매도)
- 목표가 (최고/평균/최저)
- 상승 여력 및 투자 전망
- 분석가 커버리지 신뢰도
입력: 분석가 의견을 확인할 주식 심볼"""
    )

def create_web_search_tool():
    """웹 검색 도구"""
    try:
        search = GoogleSearchAPIWrapper()
        
        def search_wrapper(query):
            try:
                enhanced_query = f"{query} 주식 투자 분석 최신"
                return search.run(enhanced_query)
            except Exception as e:
                return f"웹 검색 중 오류 발생: {e}"
        
        return Tool(
            name="Web_Search",
            func=search_wrapper,
            description="""최신 뉴스 및 시장 동향을 검색합니다.
이 도구는 다음과 같은 경우에 사용하세요:
- 최신 기업 뉴스나 공시 정보
- 업계 동향 및 정책 변화
- 전문가 의견 및 시장 전망
입력: 검색할 키워드나 기업명"""
        )
    except Exception as e:
        print(f"❌ Web Search Tool 생성 실패: {e}")
        return None

def run_agent_query(agent, query):
    """Agent 쿼리 실행"""
    print(f"\n[💬 질문] {query}")
    print(f"[🧠 AI 투자 분석가 추론 과정]")
    try:
        result = agent.run(query)
        print(f"\n[📊 투자 분석 결과] {result}")
        print(f"\n⚠️  투자 위험 고지: 모든 투자 결정은 개인의 책임이며, 이 분석은 참고용입니다.")
        return result
    except Exception as e:
        return f"❌ 질의 처리 중 오류 발생: {e}"

if __name__ == "__main__":
    print("🚀 실데이터 기반 주식 투자 분석 Agent를 시작합니다...")
    
    # LLM 초기화
    llm = initialize_llm()
    
    # 실데이터 도구들 생성
    tools = []
    
    print("🔧 분석 도구들을 준비 중...")
    
    # 1. 실시간 주식 데이터
    stock_data_tool = create_real_time_stock_data_tool()
    tools.append(stock_data_tool)
    print("✅ 실시간 주식 데이터 도구")
    
    # 2. 재무제표 분석
    financial_tool = create_financial_statements_tool()
    tools.append(financial_tool)
    print("✅ 재무제표 분석 도구")
    
    # 3. 시장 비교 분석
    market_tool = create_market_comparison_tool()
    tools.append(market_tool)
    print("✅ 시장 비교 분석 도구")
    
    # 4. 경제 지표
    economic_tool = create_economic_indicators_tool()
    tools.append(economic_tool)
    print("✅ 경제 지표 분석 도구")
    
    # 5. 분석가 의견
    analyst_tool = create_analyst_recommendations_tool()
    tools.append(analyst_tool)
    print("✅ 분석가 의견 도구")
    
    # 6. 웹 검색
    web_tool = create_web_search_tool()
    if web_tool:
        tools.append(web_tool)
        print("✅ 웹 검색 도구")
    
    print(f"\n🎯 총 {len(tools)}개의 실데이터 분석 도구가 준비되었습니다!")
    
    # ReAct Agent 초기화
    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
        early_stopping_method="generate"
    )
    
    if agent:
        print("\n💎 실데이터 기반 AI 투자 분석가가 준비되었습니다!")
        print("📊 제공 서비스:")
        print("  🔸 실시간 주가 및 기업 정보")
        print("  🔸 실제 재무제표 기반 분석")
        print("  🔸 시장/섹터 비교 분석")
        print("  🔸 주요 경제 지표 모니터링")
        print("  🔸 분석가 목표가 및 추천 등급")
        print("  🔸 최신 뉴스 및 시장 동향")
        
        print("\n💡 사용 예시:")
        print("  - 'AAPL 종합 분석해줘'")
        print("  - '삼성전자 005930 재무제표 분석'")
        print("  - '테슬라 TSLA 분석가 의견은?'")
        print("  - '현재 경제 지표 상황은?'")
        
        print("\n질문을 입력해주세요. (종료하려면 'exit' 입력)")
        
        while True:
            user_query = input("\n📈 > ")
            if user_query.lower() == 'exit':
                print("📊 투자 분석 시스템을 종료합니다. 성공적인 투자하세요! 💎")
                break
            if not user_query.strip():
                continue
            
            run_agent_query(agent, user_query)
    else:
        print("❌ Agent 초기화에 실패했습니다.")