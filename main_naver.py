# -*- coding: utf-8 -*-

import os
import requests
import json
from typing import Dict, Any, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, Tool, initialize_agent, AgentType
from langchain_google_community import GoogleSearchAPIWrapper

# .env 파일에서 환경 변수 로드
load_dotenv()

def initialize_llm():
    """LLM 모델을 초기화합니다."""
    print("LLM 모델을 초기화합니다...")
    
    # LLM 모델 초기화
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.1)
    
    print("초기화 완료.")
    return llm

def search_naver_shopping(query: str, display: int = 10) -> List[Dict[str, Any]]:
    """네이버 쇼핑 검색 API를 사용하여 상품을 검색합니다."""
    client_id = os.getenv('NAVER_CLIENT_ID')
    client_secret = os.getenv('NAVER_CLIENT_SECRET')
    
    if not client_id or not client_secret:
        print("네이버 API 키가 설정되지 않았습니다. NAVER_CLIENT_ID와 NAVER_CLIENT_SECRET을 .env 파일에 설정해주세요.")
        return []
    
    url = "https://openapi.naver.com/v1/search/shop.json"
    headers = {
        'X-Naver-Client-Id': client_id,
        'X-Naver-Client-Secret': client_secret
    }
    params = {
        'query': query,
        'display': display,
        'sort': 'sim'  # 정확도순
    }
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        
        data = response.json()
        items = data.get('items', [])
        
        # 상품 정보를 정리하여 반환
        products = []
        for item in items:
            product = {
                'title': item.get('title', '').replace('<b>', '').replace('</b>', ''),
                'price': item.get('lprice', ''),
                'image': item.get('image', ''),
                'link': item.get('link', ''),
                'mallName': item.get('mallName', ''),
                'category1': item.get('category1', ''),
                'category2': item.get('category2', ''),
                'brand': item.get('brand', '')
            }
            products.append(product)
        
        return products
        
    except requests.exceptions.RequestException as e:
        print(f"네이버 쇼핑 API 요청 중 오류 발생: {e}")
        return []
    except json.JSONDecodeError as e:
        print(f"API 응답 JSON 파싱 오류: {e}")
        return []

def create_naver_shopping_tool(llm):
    """네이버 쇼핑 검색 API를 사용하는 LangChain Tool을 생성합니다."""
    
    def shopping_search_wrapper(query: str) -> str:
        """쇼핑 검색을 수행하고 결과를 포맷팅합니다."""
        products = search_naver_shopping(query, display=5)
        
        if not products:
            return "검색 결과가 없거나 API 호출에 실패했습니다."
        
        result = f"'{query}' 검색 결과 (상위 {len(products)}개):\n\n"
        
        for i, product in enumerate(products, 1):
            price_formatted = f"{int(product['price']):,}원" if product['price'] else "가격 정보 없음"
            result += f"{i}. {product['title']}\n"
            result += f"   💰 가격: {price_formatted}\n"
            result += f"   🏪 판매처: {product['mallName']}\n"
            if product['brand']:
                result += f"   🏷️ 브랜드: {product['brand']}\n"
            if product['category1'] or product['category2']:
                categories = [cat for cat in [product['category1'], product['category2']] if cat]
                result += f"   📂 카테고리: {' > '.join(categories)}\n"
            result += f"   🔗 링크: {product['link']}\n\n"
        
        return result
    
    tool = Tool(
        name="Naver_Shopping_Search",
        func=shopping_search_wrapper,
        description="""
        네이버 쇼핑에서 실시간으로 상품을 검색하는 도구입니다.
        상품명, 브랜드명, 카테고리 등으로 검색할 수 있으며, 최신 가격 정보와 구매 링크를 제공합니다.
        예시: '노트북', 'LG 모니터', '무선 이어폰', '게이밍 키보드' 등
        """
    )
    return tool

def create_web_search_tool():
    """일반적인 웹 검색 기능을 수행하는 LangChain Tool을 생성합니다."""
    try:
        search = GoogleSearchAPIWrapper()

        def search_wrapper(query):
            try:
                return search.run(query)
            except Exception as e:
                return f"웹 검색 중 오류가 발생했습니다: {e}"

        tool = Tool(
            name="Web_Search",
            func=search_wrapper,
            description="""
            인터넷에서 일반적인 정보를 검색하는 도구입니다.
            사전에 수집된 상품 데이터베이스에 없는 최신 정보, 일반 지식, 트렌드, 뉴스 등
            광범위한 질문에 사용하세요.
            예시: '2024년 최고의 게이밍 모니터 트렌드는?', '모니터 구매 시 고려할 점은?', 'OLED 모니터의 장단점은?', '오늘 서울 날씨는?'
            """
        )
        return tool
    except Exception as e:
        print(f"Google Search API Tool 생성 중 오류 발생: {e}")
        print("GOOGLE_API_KEY와 GOOGLE_CSE_ID 환경 변수가 올바르게 설정되었는지 확인하세요.")
        return None

def run_agent_query(agent, query):
    """Agent를 사용하여 질의를 실행하고 답변을 반환합니다."""
    print(f"\n[💬 질문] {query}")
    try:
        result = agent.run(query)
        print(f"[🤖 답변] {result}")
        return result
    except Exception as e:
        return f"질의 처리 중 오류 발생: {e}"

if __name__ == "__main__":
    # LLM 초기화
    llm = initialize_llm()
    
    # 네이버 쇼핑 검색 Tool 생성
    naver_shopping_tool = create_naver_shopping_tool(llm)
    
    # 웹 검색 Tool 생성
    web_search_tool = create_web_search_tool()

    tools = [tool for tool in [naver_shopping_tool, web_search_tool] if tool is not None]

    # Agent 초기화
    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.OPENAI_FUNCTIONS,
        verbose=True, # Agent의 내부 동작을 확인하기 위해 True로 설정
        handle_parsing_errors=True # 파싱 오류 발생 시 처리
    )

    # 터미널 기반 Q&A 루프
    if agent:
        print("\n🛒 네이버 쇼핑 검색 AI 어시스턴트가 준비되었습니다!")
        print("실시간으로 네이버 쇼핑 상품을 검색하고 추천받을 수 있습니다.")
        print("질문을 입력해주세요. (종료하려면 'exit' 입력)")
        
        # 네이버 API 키 확인
        client_id = os.getenv('NAVER_CLIENT_ID')
        client_secret = os.getenv('NAVER_CLIENT_SECRET')
        if not client_id or not client_secret:
            print("\n⚠️  네이버 API 키가 설정되지 않았습니다.")
            print("📝 .env 파일에 NAVER_CLIENT_ID와 NAVER_CLIENT_SECRET을 설정해주세요.")
            print("네이버 개발자 센터(https://developers.naver.com)에서 애플리케이션을 등록하고 API 키를 발급받으세요.")
        else:
            print("✅ 네이버 쇼핑 API 연결 준비 완료!")
        print()
        
        while True:
            user_query = input("\n> ")
            if user_query.lower() == 'exit':
                print("프로그램을 종료합니다.")
                break
            if not user_query.strip():
                continue
            
            run_agent_query(agent, user_query)