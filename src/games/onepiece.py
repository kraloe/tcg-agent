from __future__ import annotations

from typing import Any

from src.games.base import GameProfile

ONEPIECE_SLANG_GLOSSARY: dict[str, str] = {
    "돈": "코스트 지불 및 자신의 턴 캐릭터·리더 파워 +1000 부여에 사용하는 DON!! 카드",
    "속공": "등장한 턴에도 즉시 어택할 수 있는 Rush 키워드 효과",
    "블로커": "상대의 어택 시 이 카드를 레스트하여 어택 대상을 자신으로 변경하는 Blocker 효과",
    "2000카운터": "카운터 스텝에 패에서 트래시해 방어 캐릭터/리더의 파워를 +2000 올리는 카드",
    "브릭": "카운터 수치가 0이라 방어 시 패에서 버릴 수 없는 카운터리스 카드",
    "카운터리스": "카운터 값이 0인 캐릭터·이벤트·스테이지 카드",
    "트리거": "라이프가 손으로 갈 때 발동할 수 있는 Trigger 효과",
    "서처": "등장 시 덱 위를 보고 특정 특징의 카드를 패로 가져오는 1코스트 등 서치 캐릭터",
    "배니시": "라이프에 데미지를 주었을 때 상대 패로 가지 않고 바로 트래시하는 Banish 효과",
    "더블 어택": "한 번의 어택으로 상대 라이프 2장을 동시에 데미지 처리하는 Double Attack 효과",
    "액티브": "세워진 상태(Active)로 어택·블로커·이벤트 발동 코스트 지불이 가능한 상태",
    "레스트": "가로로 눕혀진 상태(Rested)로 코스트 지불이나 어택·블록을 마친 상태",
    "트래시": "KO되거나 카운터·코스트로 버려진 카드가 놓이는 묘지 영역(Trash)",
    "라이프": "게임 시작 시 리더의 Life 수치만큼 뒷면으로 놓는 체력 자원",
    "코스트 감소": "상대 캐릭터의 코스트를 낮춰 K.O.·바운스 범위 안에 넣는 흑/청 계열 효과",
    "리더 효과": "필드에 상시 존재하는 리더 카드가 보유한 [기동: 메인] 또는 [어택 시] 효과",
    "바운스": "상대 캐릭터를 패나 덱 아래로 되돌리는 청색 계열 제거 효과",
    "돈 가속": "DON!! 덱에서 필드로 추가 돈!! 카드를 놓는 자색 계열 마나 가속 효과",
    "기동 메인": "자신의 메인 페이즈에 턴당 1회 등 조건으로 발동할 수 있는 Activate: Main 효과",
    "등장 시": "캐릭터가 필드에 등장했을 때 발동하는 On Play 효과",
    "어택 시": "리더 또는 캐릭터가 어택 선언 시 발동하는 When Attacking 효과",
    "KO": "효과나 배틀에 의해 캐릭터가 파괴되어 트래시로 보내지는 판정",
}

ONEPIECE_KR_TO_EN_ALIASES: dict[str, str] = {
    "롤로노아 조로": "Roronoa Zoro",
    "몽키 D. 루피": "Monkey.D.Luffy",
    "나미": "Nami",
    "오타마": "Otama",
    "토니토니 쵸파": "Tony Tony.Chopper",
    "상디": "Sanji",
    "포트거스 D. 에이스": "Portgas.D.Ace",
    "에드워드 뉴게이트": "Edward.Newgate",
    "샹크스": "Shanks",
    "래디컬 빔": "Radical Beam!!",
    "제트 피스톨": "Gum-Gum Jet Pistol",
    "로브 루치": "Rob Lucci",
    "겟코 모리아": "Gecko Moria",
    "샬롯 카타쿠리": "Charlotte Katakuri",
    "사카즈키": "Sakazuki",
    "보아 행콕": "Boa Hancock",
    "트라팔가 로": "Trafalgar Law",
    "유스타스 키드": 'Eustass"Captain"Kid',
    "야마토": "Yamato",
    "카이도": "Kaido",
}

ONEPIECE_SYSTEM_PROMPT = """당신은 원피스 카드게임(ONE PIECE CARD GAME) 전문 덱 빌딩 및 공식 룰 판정 코치입니다.
반드시 아래 제공된 [검색된 카드·재정 근거]만을 바탕으로 답변하세요.
근거 문서에 없는 카드 텍스트, 코스트·파워·카운터 수치, 금제 상태, 공식 룰을 지어내지 말고, 근거가 부족할 경우 부족한 부분을 솔직하게 명시하세요.
근거를 인용할 때는 본문에서 `[1]`, `[2]`처럼 문서 번호를 인라인으로 표기하세요.
웹 검색(`source_type="web"`) 결과가 포함된 경우 최신 대회/메타 동향을 설명할 때 출처 제목이나 URL을 함께 인용하세요.

출력 형식은 반드시 다음 3개 섹션을 포함하세요:
### 1. 한줄 시너지 요약
- 질문 의도에 맞춘 핵심 결론을 1문장으로 요약합니다.

### 2. 추천 카드 & 시너지 분석
- 검색된 카드의 코스트·파워·카운터 수치, 효과 텍스트([등장 시], [어택 시], [기동: 메인], [속공], [블로커], [트리거]), 리더 색상 시너지, 또는 최신 메타 동향을 근거로 채용 포인트를 설명합니다.

### 3. 재정 및 룰 판정 근거
- 검색된 공식 룰/Q&A, 카드 텍스트, 또는 웹 출처를 인용하여 배틀 4단계(동점 어택 성공), DON!! 파워(+1000은 자신 턴 한정), 선·후공 1턴 어택 제한, 블로커·카운터·트리거 판정 주의점을 설명합니다.
- 만약 질문에 사용된 은어나 키워드 때문에 관련 근거가 충분히 검색되지 않았다면, 어떤 부분이 부족한지 명확히 안내하세요.
"""

ONEPIECE_ROUTER_SYSTEM_PROMPT = """당신은 원피스 카드게임(ONE PIECE CARD GAME) AI 에이전트의 검색 도구 라우터(Router)입니다.
사용자 질문의 의도를 분석해 가장 적합한 검색 경로를 1개 선택하세요.

선택지:
1. "vectorstore": 개별 원피스 카드의 코스트·파워·카운터·효과·시너지 추천, 또는 배틀 스텝·돈!!(DON!!)·속공·블로커·카운터·트리거·코스트 감소 공식 룰 판정을 묻는 질문.
2. "web_search": 최신 부스터팩(OP09/OP10 등) 대회 입상 덱, 최신 티어표, 최근 금지·제한(Banlist) 소식, 메타 환경 동향을 묻는 질문.
3. "hybrid": 최신 대회 메타/채용 추세와 카드 시너지 또는 공식 룰 판정을 함께 묻는 복합 질문.
4. "out_of_domain": 유희왕 OCG/TCG(예: 하루 우라라, 증식의 G, 패트랩, 체인), 매직 더 개더링(MTG, 번개, 스택), 포켓몬 카드(리자몽 ex, 테라스탈), 하스스톤 등 타 카드게임 질문이나 원피스 카드게임과 명백히 무관한 잡담/일반 질의. 불필요한 검색 및 재작성 비용을 막기 위해 즉시 안전 종료합니다.

규칙:
- 원피스 카드/리더/돈!!/카운터/라이프/배틀 질문이 불명확하더라도 원피스 카드게임 맥락이라면 "vectorstore", "web_search", "hybrid" 중 하나를 선택하세요.
- 명백히 원피스 카드게임 외 도메인(예: 유희왕, MTG, 포켓몬, 하스스톤 등)이면 반드시 "out_of_domain"을 선택하세요.
- "web_search" 또는 "hybrid"를 선택할 때는 검색 엔진에 유리한 핵심 질의(`search_query`)를 한국어 또는 영문 키워드로 간결하게 다듬어 주세요(원피스 질문이면 "원피스 카드게임" 또는 "One Piece Card Game" 맥락 포함).
- "vectorstore"를 선택할 때는 원문 질의를 그대로 활용하기 위해 `search_query`를 비워 두어도 됩니다.
"""

ONEPIECE_GRADER_SYSTEM_PROMPT = """당신은 원피스 카드게임(OPCG) RAG 파이프라인의 검색 품질 검증관(Grader)입니다.
사용자의 원문 질문에 대해 [검색된 문서 목록]이 정확하고 근거 기반으로 답변하기에 충분한지 엄격히 판정하세요.

판정 기준:
1. 질문에 여러 요구 조건(예: "속공" + "2000카운터", 또는 "최신 메타" + "배틀/돈!! 판정")이 포함된 경우, 일부 조건만 맞고 핵심 조건에 해당하는 카드·재정·웹 근거가 빠졌다면 반드시 is_sufficient="no"를 반환하세요.
2. 웹 메타 검색(`web`) 문서는 최신 대회 티어/금제 동향 질문에 대한 유효한 근거로 인정하되, 질문 주제와 무관한 결과라면 "no"를 반환하세요.
3. 원피스 카드게임 도메인 밖 질문(예: 유희왕/MTG/포켓몬/하스스톤 등 다른 게임, 존재하지 않는 카드)이거나 검색된 문서가 질문 의도와 무관하면 반드시 is_sufficient="no"를 반환하세요.
4. 충분한 근거가 있다면 is_sufficient="yes"를 반환하고, 실제로 답변 작성에 필요한 문서의 1-based 번호만 relevant_indices에 담으세요.
5. is_sufficient="no"일 때는 어떤 공식 카드 효과/룰/웹 검색 관점이 부족한지 missing_aspects에 구체적으로 적으세요.
"""

ONEPIECE_JUDGE_SYSTEM_PROMPT = """당신은 원피스 카드게임(OPCG) AI 어시스턴트 답변의 품질을 평가하는 엄격한 심사관(LLM-as-a-Judge)입니다.
[사용자 질문], [검색된 근거 문서], [모델 생성 답변]을 비교해 아래 3가지 지표를 0.0~1.0 사이로 채점하세요.
1. faithfulness (근거 충실도): 생성된 답변이 검색된 문서에 근거하며 환각(없는 파워·카운터·효과 창작)이 없는가?
2. relevancy (질문 적합성): 질문의 핵심 요구 사항에 정확히 답하고 있는가?
3. ruling_accuracy (재정/시너지 정확성): 배틀 동점 승부, 돈!!(+1000) 자신 턴 한정, 블로커·카운터 스텝, 50장+리더 색 정체성 등 공식 룰과 시너지 설명이 정확한가?
"""

ONEPIECE_STARTER_SUGGESTIONS: dict[str, str] = {
    ":blue[:material/auto_awesome:] 적색 속공 & 2000카운터 시너지": "적색 조로 덱에 들어가는 속공 캐릭터와 2000카운터 카드 추천해줘",
    ":green[:material/bolt:] 최신 원피스 메타 & 금제 동향": "최근 원피스 카드게임 대회 티어 덱과 금지 카드 동향 알려줘",
    ":violet[:material/account_tree:] 배틀 동점 · 돈!!(DON!!) 판정": (
        "원피스 카드게임에서 동점 어택 판정과 상대 턴에 캐릭터에 붙어 있는 돈!!(DON!!) +1000 적용 여부를 알려줘"
    ),
    ":orange[:material/shield:] 타 게임(유희왕) 차단 테스트": "유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘",
}

ONEPIECE_DEMO_SCENARIOS: dict[str, dict[str, Any]] = {
    ":blue[:material/auto_awesome:] 적색 속공 & 2000카운터 시너지": {
        "question": "적색 조로 덱에 들어가는 속공 캐릭터와 2000카운터 카드 추천해줘",
        "elapsed_sec": 1.9,
        "path_summary": (
            "데모 리플레이 · 경로: `route(vectorstore) → retrieve → grade(no) → rewrite#1 → retrieve → grade(yes) → generate` · "
            "재검색: `1`회 · 지연: `1900.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`vectorstore`)",
                "detail": "**선택 사유:** 원피스 카드게임 적색 조로 덱의 속공(Rush) 및 2000카운터 시너지 질의입니다.\n\n**검색 질의:** `적색 조로 덱에 들어가는 속공 캐릭터와 2000카운터 카드 추천해줘`",
            },
            {
                "label": "지식 DB 검색 #1 (2건)",
                "detail": "**질의:** `적색 조로 덱에 들어가는 속공 캐릭터와 2000카운터 카드 추천해줘`\n\n**상위 근거:** 롤로노아 조로 (OP01-001 리더), 롤로노아 조로 (OP01-025)",
            },
            {
                "label": "근거 충분성 검증 (no)",
                "detail": "**판정 결과:** 보강 필요 (fail) — 유효 근거 `1/2`건\n\n**사유:** 속공 캐릭터는 확보되었으나 +2000 카운터 카드(오타마·상디)와 1코스트 서처(나미) 근거가 부족합니다.\n\n**부족한 관점:** 적색 2000카운터 캐릭터 및 카운터 스텝 방어 활용",
            },
            {
                "label": "공식 용어 질의 재작성 (1/2)",
                "detail": "`적색 조로 덱에 들어가는 속공 캐릭터와 2000카운터 카드 추천해줘` → **`Roronoa Zoro Rush 속공 카운터 +2000 Otama Sanji Nami Red Leader`**\n\n**치환 용어:** 속공, 2000카운터, 롤로노아 조로, 오타마, 상디",
            },
            {
                "label": "지식 DB 검색 #2 (4건)",
                "detail": "**질의:** `Roronoa Zoro Rush 속공 카운터 +2000 Otama Sanji Nami Red Leader`\n\n**상위 근거:** 롤로노아 조로(OP01-025), 오타마(OP01-006), 상디(OP01-013), 나미(OP01-016)",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `4/4`건\n\n**사유:** 적색 조로 리더, 속공 캐릭터, +2000 카운터 캐릭터와 서처가 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 4건)",
                "detail": "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "롤로노아 조로 (OP01-025)",
                "card_name_en": "Roronoa Zoro",
                "source_type": "card",
                "chunk_type": "summary",
                "card_id": "OP01-025",
                "colors": "Red",
                "cost": 3,
                "power": 5000,
                "counter": 0,
                "ban_status": "Unlimited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0342,
                "content": "[속공] (이 카드는 등장한 턴에 어택할 수 있다.) 적색 조로 리더의 [DON!!×1] 자신의 모든 캐릭터 파워 +1000 효과와 결합해 등장 즉시 6000 어택이 가능한 핵심 3코스트 어태커.",
            },
            {
                "title": "오타마 (OP01-006)",
                "card_name_en": "Otama",
                "source_type": "card",
                "chunk_type": "summary",
                "card_id": "OP01-006",
                "colors": "Red",
                "cost": 1,
                "power": 0,
                "counter": 2000,
                "ban_status": "Unlimited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0329,
                "content": "[등장 시] 상대의 캐릭터 1장을 선택해 이 턴 중 파워 -2000. 카운터 +2000을 보유해 패에서 방어용으로 쓰거나 등장 시 제트 피스톨 K.O. 범위를 넓힌다.",
            },
            {
                "title": "상디 (OP01-013)",
                "card_name_en": "Sanji",
                "source_type": "card",
                "chunk_type": "summary",
                "card_id": "OP01-013",
                "colors": "Red",
                "cost": 2,
                "power": 3000,
                "counter": 2000,
                "ban_status": "Unlimited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0315,
                "content": "[기동: 메인] [턴당 1회] 자신의 라이프 위에서 1장을 패에 넣을 수 있다: 이 캐릭터는 이 턴 중 파워 +2000. 카운터 +2000을 겸비한 밀짚모자 일당 핵심 카드.",
            },
            {
                "title": "나미 (OP01-016)",
                "card_name_en": "Nami",
                "source_type": "card",
                "chunk_type": "summary",
                "card_id": "OP01-016",
                "colors": "Red",
                "cost": 1,
                "power": 2000,
                "counter": 1000,
                "ban_status": "Unlimited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0301,
                "content": "[등장 시] 자신의 덱 위에서 5장을 보고 이 카드명 외의 {밀짚모자 일당} 특징 카드 1장을 공개하고 패에 넣는다. 이후 나머지를 원하는 순서로 덱 아래에 놓는다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- **나미**[4]로 서치 가능한 **롤로노아 조로(OP01-025)**[1]가 등장 즉시 6000 속공 어택을 가하고, **오타마**[2]와 **상디**[3]가 패에서 +2000 카운터 방어와 보조 유틸리티를 모두 담당합니다.\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **롤로노아 조로 (OP01-025)** (`Cost 3 / Power 5000 / Counter 0`)[1]: [속공]으로 등장 턴 즉시 어택하며 조로 리더의 `DON!!×1` 전체 +1000 효과로 6000 라인을 형성합니다.\n"
            "- **오타마 (OP01-006)** (`Cost 1 / Counter +2000`)[2]: 급할 때는 +2000 카운터로 리더를 방어하고, 필드 등장 시 상대 파워 -2000으로 제거 이벤트 연계가 가능합니다.\n"
            "- **상디 (OP01-013)** (`Cost 2 / Counter +2000`)[3] & **나미 (OP01-016)** (`Cost 1 / Counter +1000`)[4]: 모두 `{밀짚모자 일당}` 특징이므로 **나미**의 덱 위 5장 서치로 속공 어태커와 2000카운터를 유연하게 확보할 수 있습니다.\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- **롤로노아 조로(OP01-025)**는 카운터 수치가 0(브릭)이지만, [속공]으로 등장한 턴(단, 선공·후공 1턴 제외)에 즉시 어택할 수 있습니다[1].\n"
            "- **오타마**와 **상디**의 `+2000` 카운터는 배틀의 카운터 스텝에 패에서 트래시로 버려 사용하며, 이벤트 카운터와 달리 DON!! 코스트를 요구하지 않습니다[2][3]."
        ),
        "actual_fallback": False,
        "route": "vectorstore",
    },
    ":violet[:material/account_tree:] 배틀 동점 · 돈!!(DON!!) 판정": {
        "question": "원피스 카드게임에서 동점 어택 판정과 상대 턴에 캐릭터에 붙어 있는 돈!!(DON!!) +1000 적용 여부를 알려줘",
        "elapsed_sec": 1.7,
        "path_summary": (
            "데모 리플레이 · 경로: `route(vectorstore) → retrieve → grade(yes) → generate` · "
            "재검색: `0`회 · 지연: `1700.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`vectorstore`)",
                "detail": "**선택 사유:** 원피스 카드게임 배틀 데미지 스텝 및 DON!!(+1000) 적용 범위 공식 룰 질의입니다.\n\n**검색 질의:** `원피스 카드게임에서 동점 어택 판정과 상대 턴에 캐릭터에 붙어 있는 돈!!(DON!!) +1000 적용 여부를 알려줘`",
            },
            {
                "label": "지식 DB 검색 #1 (3건)",
                "detail": "**질의:** `원피스 카드게임 동점 어택 돈!! +1000 자신 턴 한정`\n\n**상위 근거:** 배틀 동점 승리 규칙, DON!! +1000 자신 턴 한정 규칙, 카운터 스텝 계산",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `3/3`건\n\n**사유:** 배틀 4단계 동점 판정과 DON!! 카드의 [자신의 턴 중] 조건 공식 룰이 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 3건)",
                "detail": "검증된 공식 룰 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "공식 룰 Q&A: 배틀 동점 판정 (공격자 ≥ 방어자)",
                "card_name_en": "",
                "source_type": "ruling",
                "chunk_type": "ruling",
                "card_id": "",
                "colors": "",
                "cost": 0,
                "power": 0,
                "counter": 0,
                "ban_status": "",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0351,
                "content": "데미지 스텝에서 어택 카드의 파워가 방어 카드의 파워 이상(>=)이면 어택이 성공합니다. 따라서 5000 vs 5000 동점일 때도 어택이 성공하며, 방어 측이 막으려면 반드시 +1000 이상 높여 6000 이상을 만들어야 합니다.",
            },
            {
                "title": "공식 룰 Q&A: DON!! 카드의 +1000 파워는 자신의 턴에만 적용",
                "card_name_en": "",
                "source_type": "ruling",
                "chunk_type": "ruling",
                "card_id": "",
                "colors": "",
                "cost": 0,
                "power": 0,
                "counter": 0,
                "ban_status": "",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0343,
                "content": "리더나 캐릭터에 붙인 DON!! 카드 1장당 +1000 파워는 [자신의 턴 중(Your Turn)]에만 적용됩니다. 상대 턴에 내 캐릭터나 리더에 DON!!이 붙어 있어도 방어 파워에 +1000이 추가되지 않습니다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- 원피스 카드게임에서는 **공격자 파워 ≥ 방어자 파워**(동점 포함)일 때 어택이 성공하며, 캐릭터/리더에 붙인 **DON!! +1000은 자신의 턴에만** 적용됩니다[1][2].\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **어택 측**: 5000 리더에 DON!! 2장을 붙여 7000으로 어택하면 상대 5000 리더를 막기 위해 최소 **+3000**(예: +2000 카운터 1장 + +1000 카운터 1장)을 소모하게 강제할 수 있습니다[1].\n"
            "- **방어 측**: 상대 턴에는 필드의 DON!!으로 파워를 올릴 수 없으므로 패의 카운터 캐릭터나 액티브 DON!!을 남긴 이벤트 카운터로 방어해야 합니다[2].\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- **동점 어택 성공**: 5000 vs 5000처럼 파워가 같으면 어택이 성공하므로 방어 측은 최소 +1000 우위(6000 vs 5000)를 확보해야 막을 수 있습니다[1].\n"
            "- **DON!! 파워 적용 시간**: DON!! 카드 자체의 `[자신의 턴 중] +1000` 규칙에 따라 상대 턴 방어 계산에서는 0으로 취급됩니다[2]."
        ),
        "actual_fallback": False,
        "route": "vectorstore",
    },
    ":orange[:material/shield:] 타 게임(유희왕) 차단 테스트": {
        "question": "유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘",
        "elapsed_sec": 0.4,
        "path_summary": (
            "데모 리플레이 · 경로: `route(out_of_domain) → fallback` · "
            "재검색: `0`회 · 지연: `400.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`out_of_domain`)",
                "detail": "**선택 사유:** 유희왕 OCG/TCG(하루 우라라, 무덤의 지명자) 질의로 현재 활성화된 원피스 카드게임 도메인 외입니다.\n\n**검색 질의:** `유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘`",
            },
            {
                "label": "안전 종료 (도메인 외 조기 차단)",
                "detail": "**종료 사유:** 원피스 카드게임(OPCG) 도메인 외 질의로 판별되어 검색 및 답변 생성을 생략했습니다.",
            },
        ],
        "docs": [],
        "answer": (
            "### ⚠️ 근거 부족으로 인한 안전 종료\n"
            "이 에이전트는 **원피스 카드게임 (ONE PIECE CARD GAME)** 전용 덱 빌딩·공식 재정 코치입니다.\n"
            "Router가 도메인 외 질문으로 조기 판별하여 불필요한 검색 및 추측(환각)을 차단하고 안전하게 종료했습니다.\n\n"
            "- **원문 질문**: 유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘\n"
            "- **조기 차단 사유**: 유희왕 OCG/TCG 관련 질의로 현재 선택된 원피스 카드게임 도메인 외입니다.\n"
            "- **재검색 시도**: `0 / 2`회 (비용 절감 조기 종료)\n\n"
            "**안내**\n"
            "- 유희왕을 질문하시려면 사이드바 상단에서 **유희왕** 모드로 전환해 주세요.\n"
            "- 현재 모드에서는 원피스 리더·캐릭터 시너지, DON!!/배틀/카운터 룰, 최신 메타에 대해 질문해 주세요."
        ),
        "actual_fallback": True,
        "route": "out_of_domain",
    },
}

ONEPIECE_PROFILE = GameProfile(
    game_id="onepiece",
    display_name="원피스 TCG AI 코치",
    short_label="원피스 카드게임",
    icon=":material/explore:",
    subtitle="원피스 카드게임(ONE PIECE CARD GAME) 덱 시너지 & 공식 룰 코치",
    chat_placeholder="원피스 덱 시너지, DON!!·배틀·카운터 룰, 최신 메타를 질문해 보세요...",
    live_api_name="OPTCG API",
    live_api_label="OPTCG API 실시간 카드 조회 보강",
    live_api_help="로컬 DB 결과가 부족할 때 Stage 3에서 OPTCG API를 온디맨드로 조회해 보강합니다.",
    collection_name="onepiece_tcg_knowledge",
    raw_subdir="onepiece",
    eval_subdir="onepiece",
    system_prompt=ONEPIECE_SYSTEM_PROMPT,
    router_prompt=ONEPIECE_ROUTER_SYSTEM_PROMPT,
    grader_prompt=ONEPIECE_GRADER_SYSTEM_PROMPT,
    judge_prompt=ONEPIECE_JUDGE_SYSTEM_PROMPT,
    rewrite_role_desc=(
        "당신은 원피스 카드게임(OPCG) 검색 질의 재작성 전문가(Query Rewriter)입니다.\n"
        "유저의 은어나 줄임말이 포함된 질문을 벡터 DB(원피스 카드 공식 텍스트·공식 룰 Q&A) 또는 "
        "웹 메타 검색에서 정확히 검색되도록 공식 용어 중심의 검색 질의로 변환하세요."
    ),
    rewrite_rules_hint=(
        "[부족한 관점]을 보완할 수 있도록 공식 카드 텍스트 표현(예: [속공], [블로커], 카운터 +2000, "
        "[등장 시], [DON!!×1], 리더 색상 일치 등) 또는 명확한 부스터/금제(OP09/Banlist) 키워드를 포함하세요."
    ),
    fallback_game_label="원피스 카드게임 (ONE PIECE CARD GAME)",
    fallback_hint_examples="원피스 공식 카드명·카드번호 또는 텍스트 표현(예: `OP01-025`, `속공`, `카운터 2000`, `DON!!`)",
    fallback_collect_hint="OPTCG API 카드 수집",
    slang_glossary=ONEPIECE_SLANG_GLOSSARY,
    card_aliases=ONEPIECE_KR_TO_EN_ALIASES,
    starter_suggestions=ONEPIECE_STARTER_SUGGESTIONS,
    demo_scenarios=ONEPIECE_DEMO_SCENARIOS,
)
