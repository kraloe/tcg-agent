# 🃏 Multi-TCG AI 덱 시너지 & 공식 룰 판정 에이전트 (유희왕 · MTG · 포켓몬 · 원피스 완전 격리)

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20RAG-6366F1)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini%20%2F%20GPT--4o-10A37F?logo=openai&logoColor=white)
![ChromaDB](https://img.shields.io/badge/VectorDB-Chroma%20%2B%20BM25%20RRF-FF6F00)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%201.57%2B%20Multipage-FF4B4B?logo=streamlit&logoColor=white)
![CI](https://img.shields.io/badge/CI-Ruff%20%2B%20Pytest-22C55E)

> **유저가 사이드바에서 활성 TCG(`유희왕` / `MTG` / `포켓몬` / `원피스`)를 선택하면 데이터·Chroma 컬렉션·BM25 인덱스·은어 사전·프롬프트·대화 이력·도구·벤치마크가 물리적으로 완전 격리되어 동작하는 프로덕션급 Multi-TCG Agentic RAG 시스템**

---

## 1. 프로젝트 배경 및 아키텍처 차별점

유희왕 OCG/TCG는 **27,000장 이상의 누적 카드 풀**, 매 분기 바뀌는 **금제 리스트**, 그리고 발동 조건(`:`)/코스트(`;`)/효과 처리가 얽힌 **복잡한 체인 룰**로 인해 진입 장벽이 높은 도메인입니다. 기존의 단순 선형 RAG 파이프라인은 다음과 같은 한계를 보입니다.

| 구분 | 기본 선형 RAG | 제안 모델: TCG Multi-Tool Agentic RAG |
| --- | --- | --- |
| **검색 엔진** | 단일 벡터 유사도 검색만 수행 | **한국어/영문 BM25 + Chroma 임베딩 RRF 하이브리드 결합** |
| **제어 흐름** | 단일 검색(`Retrieve`) 후 즉시 답변 생성 | `Router → Retrieve/Web/Hybrid(병렬) → Grader → Rewrite ↻` 순환 제어 |
| **은어/줄임말 대응** | `패트랩`, `케어`, `착지점` 검색 실패 시 환각 발생 | `Grader` 피드백 + **22종 유희왕 은어 사전** 기반 공식 용어 치환 재검색 |
| **도메인 외(OOD) 차단** | 타 게임 질문에도 검색/생성 수행 후 환각 발생 | `Router`의 **`out_of_domain` 조기 차단** + `max_retries` 상한 `Fallback` |
| **대화 & 스트리밍** | 단발성 질의응답 | **멀티턴 대화 문맥 반영**, 실시간 추론 타임라인 & 토큰 스트리밍 |
| **관측성 & 정량 평가** | 오류 구간 및 비용 파악 어려움 | **답변/검색 분리 채점**, LLM-as-a-Judge, 토큰/예상 비용(USD) 추적, LangSmith 연동 |

---

## 2. 시스템 아키텍처 (LangGraph Stage 3)

```mermaid
flowchart TD
    START([START]) --> route_query["route_query (Router)"]
    route_query -- vectorstore --> retrieve["retrieve (BM25 + Chroma RRF)"]
    route_query -- web_search --> web_search["web_search (Tavily / DuckDuckGo)"]
    route_query -- hybrid --> hybrid_retrieve["hybrid_retrieve (병렬 Vector+BM25 + Web)"]
    route_query -- out_of_domain --> fallback["fallback (조기 차단 / 안전 종료)"]

    retrieve --> grade_documents["grade_documents (Grader)"]
    web_search --> grade_documents
    hybrid_retrieve --> grade_documents

    grade_documents -- "yes (근거 충분)" --> generate["generate (인라인 인용·시너지·재정)"]
    grade_documents -- "no (retry < max_retries)" --> rewrite["rewrite (은어 → 공식 용어)"]
    grade_documents -- "no (retry >= max_retries)" --> fallback

    rewrite -- vectorstore --> retrieve
    rewrite -- web_search --> web_search
    rewrite -- hybrid --> hybrid_retrieve

    generate --> END([END])
    fallback --> END
```

---

## 3. 단계적 확장 과정 (Stage 1 → Stage 4+)

| Stage | 핵심 목표 | 주요 구현 내용 |
| --- | --- | --- |
| **Stage 1** | 기본 선형 RAG MVP | YGOPRODeck API 수집 + 한국어 시드/재정 PSCT 의미 청킹 + `retrieve → generate` |
| **Stage 2** | Agentic 순환 루프 | Pydantic 구조화 `Grader`, 22종 유희왕 은어 사전 기반 `Rewrite`, `max_retries` 상한 `Fallback` |
| **Stage 3** | Multi-Tool 라우팅 & 하이브리드 | `Router` (`vectorstore` / `web_search` / `hybrid` / `out_of_domain`), **BM25+Vector RRF**, 병렬 하이브리드 검색 |
| **Stage 4+** | 프로덕션 관측성, 평가 & 4-Page UI | 토큰·비용 추적, 답변/검색 분리 평가 + LLM-as-a-Judge, Streamlit 4-Page 대시보드, Ruff/CI/Docker |

---

## 4. 핵심 엔지니어링 설계

1. **한국어/영문 BM25 + Chroma RRF 하이브리드 검색 (`src/retrieval/hybrid.py`)**
   - 형태소 분석기 의존성 없이 한글 2-gram + 영문/숫자 토큰화를 결합한 Okapi BM25 인덱스를 구축하고, Chroma Dense 검색과 가중 **Reciprocal Rank Fusion(RRF)**으로 결합해 정확한 카드명(`무덤의 지명자`)과 의미 질의를 모두 안정적으로 검색합니다.
2. **PSCT 의미 단위 청킹 & 아트워크 역보강 (`src/ingestion/chunker.py`)**
   - 카드 전문을 단순 글자 수로 자르지 않고 **카드 요약(`summary`) + 발동 조건(`condition`) + 코스트(`cost`) + 효과 처리(`effect`)**로 분할하고, YGOPRODeck API의 `image_url`과 `archetype`을 시드 카드에 자동 역보강합니다.
3. **도메인 외(OOD) 조기 차단 & 멀티턴 문맥 (`src/graph/nodes.py`, `workflow.py`)**
   - 타 카드게임(포켓몬·MTG·하스스톤 등) 질의는 `route_query`가 `out_of_domain`으로 즉시 `fallback` 분기해 검색·재작성 API 비용을 0으로 줄입니다.
   - 최근 대화 이력(`chat_history`)을 Router·Rewriter·Generator에 전달해 후속 질문에서도 문맥을 유지합니다.
4. **답변 vs 검색 분리 정량 평가 & LLM-as-a-Judge (`src/evaluation/benchmark.py`)**
   - 생성 답변(`keyword_hit_rate`)과 검색 문서(`retrieval_keyword_hit_rate`) 적중률을 분리해 검색은 됐지만 답변에 누락되는 경우를 정확히 포착하며, `--judge` 옵션으로 충실도·적합성·재정 정확성을 자동 채점합니다.
5. **토큰·비용 관측성 & Streamlit Cloud Secrets 호환 (`src/observability/`, `src/config.py`)**
   - `TokenUsageCallbackHandler`로 매 실행의 입력/출력 토큰과 예상 USD 비용을 `data/traces/runs.jsonl`에 기록하고, `load_settings`가 `.env` → OS 환경 변수 → `st.secrets` 순으로 설정을 자동 통합합니다.

---

## 5. 정량 벤치마크 실행 (`data/eval/benchmark_questions.json`)

4개 카테고리 × 3문항 = **총 12문항**으로 Stage 1·2·3 성능을 정량 비교합니다.

- `slang_rewrite` (3문항): 은어/줄임말 포함 덱 시너지 질의
- `ruling_exact` (3문항): 체인 역순·제외·발동 조건 등 공식 재정 질의
- `live_meta` (3문항): 최신 OCG 대회 티어·금제 동향 및 하이브리드 질의
- `out_of_domain` (3문항): 타 카드게임 질의 → 환각 없이 `Fallback`으로 종료하는지 평가

```powershell
# 카테고리별 1문항 빠른 비교 (4문항 × 3 Stage)
.venv\Scripts\python.exe -m src.evaluation.benchmark --stages 1 2 3 --quick

# 전체 12문항 + LLM-as-a-Judge 정밀 평가
.venv\Scripts\python.exe -m src.evaluation.benchmark --stages 1 2 3 --judge
```

---

## 6. 프로젝트 구조

```text
tcg-agent/
├── app.py                              # Streamlit Multipage Entrypoint (st.navigation)
├── app_pages/                          # 4개 기능별 페이지 모듈
│   ├── chat.py                         # 멀티턴 채팅, 실시간 타임라인 & 스트리밍, 카드 근거 뷰
│   ├── knowledge.py                    # 카드·재정 탐색기, 데이터 수집/색인, Mermaid 아키텍처
│   ├── benchmark.py                    # Stage 1·2·3 정량 비교, ECharts 시각화, Judge 대시보드
│   └── traces.py                       # 실행 로그, 지연/라우트 차트, 토큰·비용 모니터링
├── src/
│   ├── config.py                       # .env / OS Env / st.secrets 통합 설정
│   ├── ingestion/                      # YGOPRODeck API 수집, PSCT 의미 청킹, Chroma 색인
│   ├── retrieval/                      # Chroma 검색기, BM25+RRF 하이브리드, Tavily/DDGS 웹 검색
│   ├── graph/                          # TCGState, 22종 은어 사전, Router/Grader/Rewrite/Fallback
│   ├── observability/                  # 구조화 로깅, LangSmith 연동, 토큰/비용 추적, JSONL 저장소
│   ├── evaluation/                     # Stage 1·2·3 벤치마크 + LLM-as-a-Judge 엔진
│   └── ui/                             # 캐시된 런타임 로더 & 공유 사이드바 컴포넌트
├── tests/                              # 오프라인 Mock & AppTest 기반 자동화 테스트
├── .github/workflows/ci.yml            # Ruff Lint + Pytest GitHub Actions CI
├── pyproject.toml                      # 패키지 메타데이터, Ruff, Pytest 설정
└── Dockerfile                          # 프로덕션 컨테이너 배포 이미지
```

---

## 7. 로컬 실행, 테스트 및 배포

### 로컬 실행
```powershell
Copy-Item .env.example .env   # OPENAI_API_KEY 입력 (또는 웹 UI 사이드바에서 직접 입력)
.venv\Scripts\python.exe -m src.ingestion.ygoprodeck --staples --limit 50
.venv\Scripts\python.exe -m src.ingestion.build_index
.venv\Scripts\streamlit.exe run app.py
```

### 테스트 & 린트
```powershell
.venv\Scripts\pytest.exe -v
```

### Docker 실행 (공개 BYOK 모드)
```bash
docker build -t tcg-agent .
docker run -p 8501:8501 -e BYOK_ONLY=true tcg-agent
```

### Streamlit Community Cloud 배포 (공개 URL + 방문자 본인 키 사용)
1. 저장소를 GitHub에 Push 합니다 (`.env`, `.venv/`, `.streamlit/secrets.toml`은 `.gitignore`로 제외).
2. [share.streamlit.io](https://share.streamlit.io)에서 **New app** → **Main file path**를 `app.py`로 지정합니다.
3. **App Settings → Secrets**에 아래 내용을 붙여넣으면, 서버 키 없이 방문자가 사이드바에서 본인 `OPENAI_API_KEY`를 입력해 사용하는 **공개 BYOK 모드**로 동작합니다(트레이스·세션 리포트도 브라우저 세션별 격리).
```toml
BYOK_ONLY = "true"
OPENAI_CHAT_MODEL = "gpt-4o-mini"
```
