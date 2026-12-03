# 🃏 유희왕 TCG AI 덱 시너지 & 공식 룰 판정 에이전트

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20RAG-6366F1)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini%20%2F%20GPT--4o-10A37F?logo=openai&logoColor=white)
![ChromaDB](https://img.shields.io/badge/VectorDB-Chroma-FF6F00)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-23%20passed-22C55E)

> **단순 벡터 검색을 넘어 조건부 분기(`Router`), 검색 결과 자체 검증(`Grader`), 은어 치환 재검색 루프(`Rewrite`), 그리고 상한 도달 안전 종료(`Fallback`)로 완성하는 지능형 TCG 덱 빌딩 & 재정 코치**
>
> 🔗 **Live Demo**: *(Streamlit Community Cloud 배포 후 URL을 여기에 입력하세요)*

---

## 1. 프로젝트 배경 및 문제 정의

유희왕 OCG/TCG는 **27,000장 이상의 누적 카드 풀**, 매 분기 바뀌는 **금제 리스트**, 그리고 발동 조건(`:`)/코스트(`;`)/효과 처리가 얽힌 **복잡한 체인 룰**로 인해 진입 장벽이 높은 도메인입니다. 기존의 단순 선형 RAG 파이프라인은 다음과 같은 한계를 보입니다.

| 구분 | 기본 선형 RAG | 제안 모델: TCG Multi-Tool Agentic RAG |
| --- | --- | --- |
| **제어 흐름** | 단일 검색(`Retrieve`) 후 즉시 답변 생성 | `Router → Retrieve/Web/Hybrid → Grader → Rewrite ↻` 순환 제어 |
| **은어/줄임말 대응** | `패트랩`, `케어`, `무덤 부활` 검색 실패 시 환각 발생 | `Grader`가 근거 부족 판정 후 `Rewrite`가 공식 카드 텍스트 용어로 자동 치환 |
| **검색 소스** | 고정된 단일 벡터 DB만 조회 | **카드·공식 재정 벡터 DB** + **실시간 대회 메타 웹 검색** 병행 (`hybrid`) |
| **환각 방지** | 도메인 외/근거 부족 질문에도 억지 답변 생성 | `retry_count` 상한(`max_retries`) 도달 시 `Fallback` 노드로 안전 종료 |
| **관측성 & 평가** | 오류 구간 파악 어려움 | 노드별 실시간 스트리밍, LangSmith 트레이싱, 로컬 JSONL 로그 & 12문항 정량 평가 |

---

## 2. 시스템 아키텍처 (LangGraph)

```mermaid
flowchart TD
    START([START]) --> route_query["route_query (Router)"]
    route_query -- vectorstore --> retrieve["retrieve (Chroma VectorDB)"]
    route_query -- web_search --> web_search["web_search (Tavily / DuckDuckGo)"]
    route_query -- hybrid --> hybrid_retrieve["hybrid_retrieve (Vector + Web)"]

    retrieve --> grade_documents["grade_documents (Grader)"]
    web_search --> grade_documents
    hybrid_retrieve --> grade_documents

    grade_documents -- "yes (근거 충분)" --> generate["generate (한줄평·시너지·재정)"]
    grade_documents -- "no (retry < max_retries)" --> rewrite["rewrite (은어 → 공식 용어)"]
    grade_documents -- "no (retry >= max_retries)" --> fallback["fallback (환각 방지 안전 종료)"]

    rewrite -- vectorstore --> retrieve
    rewrite -- web_search --> web_search
    rewrite -- hybrid --> hybrid_retrieve

    generate --> END([END])
    fallback --> END
```

---

## 3. 단계적 확장 과정 (Stage 1 → Stage 4)

| Stage | 핵심 목표 | 주요 구현 내용 |
| --- | --- | --- |
| **Stage 1** | 기본 선형 RAG MVP | YGOPRODeck API 수집 + 한국어 시드/재정 PSCT 의미 청킹 + `retrieve → generate` |
| **Stage 2** | Agentic 순환 루프 | Pydantic 구조화 `Grader`, 유희왕 은어 사전 기반 `Rewrite`, `max_retries` 상한 `Fallback` |
| **Stage 3** | Multi-Tool 라우팅 | `route_query` (`vectorstore` / `web_search` / `hybrid`) + Tavily / 무료 DuckDuckGo(`ddgs`) 연동 |
| **Stage 4** | 관측성 & 정량 검증 | LangSmith 트레이싱, 로컬 JSONL 트레이스, 12문항 벤치마크 엔진 & Streamlit 3-Tab 대시보드 |

---

## 4. 핵심 엔지니어링 설계 & 트러블슈팅

1. **영문 API 한계 극복 및 PSCT 의미 단위 청킹 (`src/ingestion/`)**
   - YGOPRODeck API v7은 한국어(`ko`)를 공식 지원하지 않아, 핵심 한국어 카드 27장 + 공식 룰북·재정 Q&A 10건(`data/raw/kr_seed_cards_rulings.json`)과 API 스테이플 카드를 영문명 기준 중복 제거 병합했습니다.
   - 카드 전문을 단순 글자 수로 자르지 않고 **카드 요약(`summary`) + 발동 조건(`condition`) + 코스트(`cost`) + 효과 처리(`effect`)** 단위로 의미 청킹하여 룰/코스트 질의의 검색 정밀도를 높였습니다.
2. **은어 → 공식 용어 치환 루프 (`src/graph/glossary.py`, `nodes.py`)**
   - 카드 텍스트 DB에는 공식 용어만 수록하고, `패트랩`·`케어`·`무덤 부활`·`퍼미션`·`초동` 등 14종 은어 사전과 `Grader`의 `missing_aspects` 피드백을 결합해 2차 재검색에서 `무덤의 지명자`, `죽은 자의 소생` 등을 정확히 찾아냅니다.
3. **무한 루프 및 도메인 외 환각 차단 (`route_after_grading`, `fallback`)**
   - `retry_count`가 `max_retries`에 도달하면 억지 생성을 차단하고 시도한 검색 질의 목록과 부족 사유를 투명하게 반환합니다.
4. **무료 웹 검색 자동 폴백 & 장애 격리 (`src/retrieval/web_search.py`)**
   - `TAVILY_API_KEY`가 없으면 무료 `DuckDuckGo (ddgs)`로 자동 전환되며, 네트워크/레이트리밋 예외 시 빈 리스트(`[]`)를 반환해 전체 그래프 크래시를 방지합니다.
5. **Windows ChromaDB 파일 잠금 회피 & 오프라인 Mock 테스트 (`tests/`)**
   - 인덱스 재구축 시 폴더 삭제(`PermissionError`) 대신 `client.delete_collection()`을 사용해 안전하게 초기화하며, API 키 없이도 전체 그래프 분기·청킹·웹검색·벤치마크를 검증하는 **23개 단위 테스트**를 구축했습니다.

---

## 5. 정량 벤치마크 평가셋 (`data/eval/benchmark_questions.json`)

4개 카테고리 × 3문항 = **총 12문항**으로 Stage 1·2·3 성능을 정량 비교합니다.

- `slang_rewrite` (3문항): 은어/줄임말 포함 덱 시너지 질의 (`패트랩 케어용 무덤 부활 카드 추천해줘` 등)
- `ruling_exact` (3문항): 체인 역순·제외·발동 조건 등 공식 재정 질의
- `live_meta` (3문항): 최신 OCG 대회 티어·금제 동향 및 하이브리드 질의
- `out_of_domain` (3문항): 타 카드게임(포켓몬·MTG·하스스톤) 질의 → 환각 없이 `Fallback`으로 종료하는지 평가

```powershell
# 카테고리별 1문항 빠른 비교 (4문항 × 3 Stage)
.venv\Scripts\python.exe -m src.evaluation.benchmark --stages 1 2 3 --quick

# 전체 12문항 벤치마크 실행 (결과는 data/eval/latest_report.json 저장)
.venv\Scripts\python.exe -m src.evaluation.benchmark --stages 1 2 3
```

> **실측 결과 기록란** *(실제 API 키로 벤치마크 실행 후 아래 표를 채워 포트폴리오에 활용하세요)*
>
> | Stage | 전체 통과율 | 키워드 적중률 | 환각 방지율(OOD) | 라우팅 정확도 | Rewrite 비율 |
> | --- | ---: | ---: | ---: | ---: | ---: |
> | Stage 1 (선형 RAG) | - | - | - | - | 0.0% |
> | Stage 2 (Agentic RAG) | - | - | - | - | - |
> | Stage 3 (Multi-Tool) | - | - | - | - | - |

---

## 6. 프로젝트 구조

```text
tcg-agent/
├── app.py                              # Streamlit 3-Tab 대시보드 (채팅 / 벤치마크 비교 / 트레이스 로그)
├── requirements.txt
├── pytest.ini
├── .env.example
├── .streamlit/
│   ├── config.toml                     # Streamlit UI 테마 & 헤드리스 배포 설정
│   └── secrets.toml.example            # Streamlit Community Cloud Secrets 템플릿
├── data/
│   ├── raw/kr_seed_cards_rulings.json  # 한국어 핵심 카드 27장 + 공식 재정 Q&A 10건
│   └── eval/benchmark_questions.json   # 12문항 정량 벤치마크 평가셋
├── src/
│   ├── config.py                       # 환경 변수 & 경로 설정
│   ├── ingestion/                      # YGOPRODeck API 수집, PSCT 의미 청킹, ChromaDB 색인
│   ├── retrieval/                      # Chroma 검색기 + Tavily/DuckDuckGo 웹 검색 클라이언트
│   ├── graph/                          # TCGState, 은어 사전, Router/Grader/Rewrite/Fallback 노드 & 그래프
│   ├── observability/                  # LangSmith 연동 및 로컬 JSONL 트레이스 저장소
│   └── evaluation/                     # Stage 1·2·3 정량 벤치마크 비교 엔진 & CLI
└── tests/                              # 오프라인 Mock 기반 23개 단위 테스트
```

---

## 7. 로컬 실행 및 배포 가이드

### 로컬 실행
```powershell
Copy-Item .env.example .env   # OPENAI_API_KEY 입력 (또는 웹 UI 사이드바에서 직접 입력)
.venv\Scripts\python.exe -m src.ingestion.ygoprodeck --staples --limit 50
.venv\Scripts\python.exe -m src.ingestion.build_index
.venv\Scripts\streamlit.exe run app.py
```

### 단위 테스트
```powershell
.venv\Scripts\pytest.exe -v
```

### Streamlit Community Cloud 배포 (무료)
1. 본 저장소를 GitHub에 Push 합니다 (`.env`, `.venv/`, `.streamlit/secrets.toml`은 `.gitignore`로 자동 제외됩니다).
2. [share.streamlit.io](https://share.streamlit.io)에서 **New app** → Repository 선택 후 **Main file path**를 `app.py`로 지정합니다.
3. **Advanced settings → Python version**은 `3.12` 또는 `3.13`을 선택합니다.
4. **Secrets**에 `.streamlit/secrets.toml.example` 형식으로 키를 넣거나, 공개 데모 시 비용 방지를 위해 비워 두고 방문자가 사이드바에서 직접 `OpenAI API Key`를 입력하도록 운영할 수 있습니다.
