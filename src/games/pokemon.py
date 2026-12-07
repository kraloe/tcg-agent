from __future__ import annotations

from typing import Any

from src.games.base import GameProfile

POKEMON_SLANG_GLOSSARY: dict[str, str] = {
    "보스": "상대의 벤치 포켓몬 1마리를 선택해 배틀 포켓몬과 교체하는 서포트 보스의 지령",
    "볼 서치": "네스트볼 또는 하이퍼볼 등 아이템으로 덱에서 포켓몬을 찾아 패에 넣거나 벤치에 내보냄",
    "에이스 스펙": "덱에 통틀어 1장만 넣을 수 있는 강력한 ACE SPEC 트레이너스 또는 특수 에너지",
    "테라스탈": "벤치에 있는 동안 공격의 데미지를 받지 않는 테라스탈(Tera) 포켓몬 규칙",
    "기절": "포켓몬의 남은 HP가 0이 되어 트래시되고 상대가 프라이즈 카드를 가져가는 판정",
    "프라이즈": "게임 시작 시 뒷면으로 6장 놓으며 상대 포켓몬을 기절시킬 때마다 가져오는 승리 조건 카드",
    "사이드 레이스": "턴당 프라이즈를 몇 장씩 교환해 먼저 6장을 모두 가져가는지 겨루는 템포 싸움",
    "벤치 저격": "상대 배틀 포켓몬이 아닌 벤치 포켓몬에게 데미지 또는 데미지 카운터를 올리는 전략",
    "데미지 카운터": "데미지(Damage) 계산이나 벤치 데미지 방어 효과를 우회해 직접 HP를 깎는 10단위 카운터",
    "에너지 가속": "턴당 1회 수동 부착 제한 외에 특성이나 기술·아이템으로 덱/트래시에서 에너지를 붙이는 효과",
    "후퇴": "자신의 배틀 포켓몬을 후퇴 비용만큼 에너지를 트래시하고 벤치 포켓몬과 교체(턴당 1회)",
    "패 견제": "모야모나 언페어 스탬프 등으로 상대 패를 덱 아래로 되돌리거나 매수를 줄이는 방해",
    "멀리건": "초기 7장 패에 기본 포켓몬이 없을 때 상대에게 공개하고 다시 섞어 7장을 뽑는 절차",
    "레귤레이션": "스탠다드 포맷 사용 가능 여부를 결정하는 카드 좌하단 알파벳 마크(G, H, I 등)",
    "로테이션": "매년 스탠다드 포맷에서 오래된 레귤레이션 마크 카드가 사용 불가로 전환되는 규칙",
    "어태커": "에너지를 붙여 상대 포켓몬을 기절시키는 주력 공격 포켓몬",
    "시스템 포켓몬": "피죤투 ex·키치키기스 ex 등 공격보다 서치/드로우 특성으로 덱을 굴리는 지원 포켓몬",
    "드로우 서포트": "박사의 연구·모야모 등 턴당 1회 사용 제한으로 패를 보충하는 서포트 카드",
    "사탕 진화": "이상한 사탕을 사용해 기본 포켓몬에서 1진화를 건너뛰고 즉시 2진화 포켓몬으로 진화",
    "카운터": "프라이즈가 상대보다 뒤처져 있을 때 강해지거나 발동하는 역전 효과(카운터 캐처 등)",
    "트래시 회수": "밤의 들것이나 슈퍼 에너지 회수로 트래시의 포켓몬·에너지를 패나 덱으로 되돌림",
    "특성 락": "상대 포켓몬의 특성(Ability) 발동 자체를 막아 전개나 서치를 차단하는 효과",
}

POKEMON_KR_TO_EN_ALIASES: dict[str, str] = {
    "리자몽 ex": "Charizard ex",
    "드래펄트 ex": "Dragapult ex",
    "가디안 ex": "Gardevoir ex",
    "피죤투 ex": "Pidgeot ex",
    "타켈라이코 ex": "Raging Bolt ex",
    "오거폰 녹색의 가면 ex": "Teal Mask Ogerpon ex",
    "키치키기스 ex": "Fezandipiti ex",
    "야느와르몽": "Dusknoir",
    "네스트볼": "Nest Ball",
    "하이퍼볼": "Ultra Ball",
    "이상한 사탕": "Rare Candy",
    "보스의 지령": "Boss's Orders",
    "모야모": "Iono",
    "박사의 연구": "Professor's Research",
    "페퍼": "Arven",
    "밤의 들것": "Night Stretcher",
    "대지의 그릇": "Earthen Vessel",
    "카운터 캐처": "Counter Catcher",
    "프라임 캐처": "Prime Catcher",
    "언페어 스탬프": "Unfair Stamp",
    "슈퍼 에너지 회수": "Superior Energy Retrieval",
    "친구 수첩": "Pal Pad",
}

POKEMON_SYSTEM_PROMPT = """당신은 포켓몬 카드 게임(Pokémon TCG) 전문 덱 빌딩 및 공식 룰 판정 코치입니다.
반드시 아래 제공된 [검색된 카드·재정 근거]만을 바탕으로 답변하세요.
근거 문서에 없는 카드 텍스트, 특성/기술 데미지, 레귤레이션 마크(G/H/I), 공식 재정을 지어내지 말고, 근거가 부족할 경우 부족한 부분을 솔직하게 명시하세요.
근거를 인용할 때는 본문에서 `[1]`, `[2]`처럼 문서 번호를 인라인으로 표기하세요.
웹 검색(`source_type="web"`) 결과가 포함된 경우 최신 대회/메타 동향을 설명할 때 출처 제목이나 URL을 함께 인용하세요.

출력 형식은 반드시 다음 3개 섹션을 포함하세요:
### 1. 한줄 시너지 요약
- 질문 의도에 맞춘 핵심 결론을 1문장으로 요약합니다.

### 2. 추천 카드 & 시너지 분석
- 검색된 카드의 특성(Ability)·기술(Attack)·트레이너스 구분(아이템/서포트/ACE SPEC), 레귤레이션 적법성, 또는 최신 메타 동향을 근거로 시너지 및 채용 포인트를 설명합니다.

### 3. 재정 및 룰 판정 근거
- 검색된 공식 룰/Q&A, 카드 텍스트, 또는 웹 출처를 인용하여 선공 1턴 제한, 테라스탈 벤치 데미지 vs 데미지 카운터, 약점·저항력, 프라이즈 판정 주의점을 설명합니다.
- 만약 질문에 사용된 은어나 키워드 때문에 관련 근거가 충분히 검색되지 않았다면, 어떤 부분이 부족한지 명확히 안내하세요.
"""

POKEMON_ROUTER_SYSTEM_PROMPT = """당신은 포켓몬 카드 게임(Pokémon TCG) AI 에이전트의 검색 도구 라우터(Router)입니다.
사용자 질문의 의도를 분석해 가장 적합한 검색 경로를 1개 선택하세요.

선택지:
1. "vectorstore": 개별 포켓몬/트레이너스/에너지 카드의 효과·특성·기술·시너지 추천, 또는 선공 1턴 제한·테라스탈·데미지 카운터·ACE SPEC·약점/저항력 공식 룰 판정을 묻는 질문.
2. "web_search": 최신 스탠다드(Standard) 대회 입상 덱, 최신 티어표, 로테이션/레귤레이션 변동, 신팩/메타 환경 동향을 묻는 질문.
3. "hybrid": 최신 대회 메타/채용 추세와 카드 시너지 또는 공식 룰 판정을 함께 묻는 복합 질문.
4. "out_of_domain": 유희왕 OCG/TCG(예: 하루 우라라, 증식의 G, 패트랩, 체인 등), 매직 더 개더링(MTG, 번개, 스펠/스택 등), 하스스톤 등 타 카드게임 질문이나 포켓몬 TCG와 명백히 무관한 잡담/일반 질의. 불필요한 검색 및 재작성 비용을 막기 위해 즉시 안전 종료합니다.

규칙:
- 포켓몬 카드/덱/프라이즈/스탠다드 질문이 불명확하더라도 포켓몬 TCG 맥락이라면 "vectorstore", "web_search", "hybrid" 중 하나를 선택하세요.
- 명백히 포켓몬 TCG 외 도메인(예: 유희왕, MTG, 하스스톤 등)이면 반드시 "out_of_domain"을 선택하세요.
- "web_search" 또는 "hybrid"를 선택할 때는 검색 엔진에 유리한 핵심 질의(`search_query`)를 한국어 또는 영문 키워드로 간결하게 다듬어 주세요(포켓몬 질문이면 "포켓몬 카드 스탠다드" 또는 "Pokemon TCG" 맥락을 자연스럽게 포함).
- "vectorstore"를 선택할 때는 원문 질의를 그대로 활용하기 위해 `search_query`를 비워 두어도 됩니다.
"""

POKEMON_GRADER_SYSTEM_PROMPT = """당신은 포켓몬 카드 게임(Pokémon TCG) RAG 파이프라인의 검색 품질 검증관(Grader)입니다.
사용자의 원문 질문에 대해 [검색된 문서 목록]이 정확하고 근거 기반으로 답변하기에 충분한지 엄격히 판정하세요.

판정 기준:
1. 질문에 여러 요구 조건(예: "사탕 진화" + "에너지 가속", 또는 "최신 스탠다드 메타" + "테라스탈 데미지 카운터 판정")이 포함된 경우, 일부 조건만 맞고 핵심 조건에 해당하는 카드·재정·웹 근거가 빠졌다면 반드시 is_sufficient="no"를 반환하세요.
2. 웹 메타 검색(`web`) 문서는 최신 대회 티어/로테이션 동향 질문에 대한 유효한 근거로 인정하되, 질문 주제와 무관한 결과라면 "no"를 반환하세요.
3. 포켓몬 TCG 도메인 밖 질문(예: 유희왕/MTG/하스스톤 등 다른 게임, 존재하지 않는 카드)이거나 검색된 문서가 질문 의도와 무관하면 반드시 is_sufficient="no"를 반환하세요.
4. 충분한 근거가 있다면 is_sufficient="yes"를 반환하고, 실제로 답변 작성에 필요한 문서의 1-based 번호만 relevant_indices에 담으세요.
5. is_sufficient="no"일 때는 어떤 공식 카드 텍스트/룰/웹 검색 관점이 부족한지 missing_aspects에 구체적으로 적으세요.
"""

POKEMON_JUDGE_SYSTEM_PROMPT = """당신은 포켓몬 카드 게임(Pokémon TCG) AI 어시스턴트 답변의 품질을 평가하는 엄격한 심사관(LLM-as-a-Judge)입니다.
[사용자 질문], [검색된 근거 문서], [모델 생성 답변]을 비교해 아래 3가지 지표를 0.0~1.0 사이로 채점하세요.
1. faithfulness (근거 충실도): 생성된 답변이 검색된 문서에 근거하며 환각(없는 특성·기술 데미지·레귤레이션 창작)이 없는가?
2. relevancy (질문 적합성): 질문의 핵심 요구 사항에 정확히 답하고 있는가?
3. ruling_accuracy (재정/시너지 정확성): 선공 1턴 제한, 테라스탈 벤치 데미지 vs 데미지 카운터, ACE SPEC 제한 등 포켓몬 TCG 공식 룰과 시너지 설명이 정확한가?
"""

POKEMON_STARTER_SUGGESTIONS: dict[str, str] = {
    ":blue[:material/auto_awesome:] 사탕 진화 & 에너지 가속": "리자몽 ex 2진화 사탕 진화와 에너지 가속 카드 조합 추천해줘",
    ":green[:material/bolt:] 최신 스탠다드 메타 & 티어": "최근 포켓몬 카드 스탠다드 대회 티어 덱과 메타 동향 알려줘",
    ":violet[:material/account_tree:] 드래펄트 ex 메타 + 테라스탈 룰": (
        "최근 포켓몬 TCG 메타에서 드래펄트 ex 채용 추세와 테라스탈 벤치 데미지 카운터 판정 주의점 알려줘"
    ),
    ":orange[:material/shield:] 타 게임(유희왕) 차단 테스트": "유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘",
}

POKEMON_DEMO_SCENARIOS: dict[str, dict[str, Any]] = {
    ":blue[:material/auto_awesome:] 사탕 진화 & 에너지 가속 시너지": {
        "question": "리자몽 ex 2진화 사탕 진화와 에너지 가속 카드 조합 추천해줘",
        "elapsed_sec": 2.0,
        "path_summary": (
            "데모 리플레이 · 경로: `route(vectorstore) → retrieve → grade(no) → rewrite#1 → retrieve → grade(yes) → generate` · "
            "재검색: `1`회 · 지연: `2000.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`vectorstore`)",
                "detail": "**선택 사유:** 포켓몬 TCG 2진화 사탕 진화 및 에너지 가속 시너지 질의입니다.\n\n**검색 질의:** `리자몽 ex 2진화 사탕 진화와 에너지 가속 카드 조합 추천해줘`",
            },
            {
                "label": "지식 DB 검색 #1 (2건)",
                "detail": "**질의:** `리자몽 ex 2진화 사탕 진화와 에너지 가속 카드 조합 추천해줘`\n\n**상위 근거:** 리자몽 ex, 피죤투 ex",
            },
            {
                "label": "근거 충분성 검증 (no)",
                "detail": "**판정 결과:** 보강 필요 (fail) — 유효 근거 `1/2`건\n\n**사유:** 리자몽 ex 자체 특성은 확보되었으나 2진화를 바로 꺼내는 아이템(이상한 사탕)과 서치 서포트(페퍼), 진화 타이밍 룰이 부족합니다.\n\n**부족한 관점:** 이상한 사탕(Rare Candy) 및 페퍼(Arven) 아이템 서치 연계·진화 룰",
            },
            {
                "label": "공식 용어 질의 재작성 (1/2)",
                "detail": "`리자몽 ex 2진화 사탕 진화와 에너지 가속 카드 조합 추천해줘` → **`기본 포켓몬 2진화 이상한 사탕 Rare Candy 페퍼 Arven Charizard ex 연옥 지배 에너지 부착`**\n\n**치환 용어:** 사탕 진화, 에너지 가속, 리자몽 ex, 페퍼",
            },
            {
                "label": "지식 DB 검색 #2 (4건)",
                "detail": "**질의:** `기본 포켓몬 2진화 이상한 사탕 Rare Candy 페퍼 Arven Charizard ex 연옥 지배 에너지 부착`\n\n**상위 근거:** 리자몽 ex, 이상한 사탕, 페퍼, 이상한 사탕 진화 공식 룰",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `4/4`건\n\n**사유:** 2진화 어태커, 사탕 서치 서포트, 에너지 가속 특성 및 진화 타이밍 룰이 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 4건)",
                "detail": "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "리자몽 ex (Charizard ex)",
                "card_name_en": "Charizard ex",
                "source_type": "card",
                "chunk_type": "summary",
                "hp": 330,
                "supertype": "Pokémon",
                "subtypes": "Stage 2, ex, Tera",
                "regulation_mark": "G",
                "legal_standard": "legal",
                "legal_expanded": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0345,
                "content": "[특성: 연옥 지배] 자신의 차례에 이 카드를 패에서 꺼내서 진화시켰을 때, 1번 사용할 수 있다. 자신의 덱에서 기본 불꽃 에너지를 3장까지 선택해서 자신의 포켓몬에게 원하는 대로 붙인다. [기술: 버닝 다크 180+] 상대가 이미 가져간 프라이즈 장수 × 30 데미지를 추가한다.",
            },
            {
                "title": "이상한 사탕 (Rare Candy)",
                "card_name_en": "Rare Candy",
                "source_type": "card",
                "chunk_type": "summary",
                "hp": 0,
                "supertype": "Trainer",
                "subtypes": "Item",
                "regulation_mark": "G",
                "legal_standard": "legal",
                "legal_expanded": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0329,
                "content": "자신의 필드의 기본 포켓몬을 1마리 선택한다. 그 포켓몬으로부터 진화하는 2진화 포켓몬을 자신의 패에서 1장 선택해서 그 포켓몬 위에 올려 진화시킨다. (자신의 첫 번째 차례 또는 이번에 내보낸 포켓몬에게는 사용할 수 없다.)",
            },
            {
                "title": "페퍼 (Arven)",
                "card_name_en": "Arven",
                "source_type": "card",
                "chunk_type": "summary",
                "hp": 0,
                "supertype": "Trainer",
                "subtypes": "Supporter",
                "regulation_mark": "G",
                "legal_standard": "legal",
                "legal_expanded": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0311,
                "content": "자신의 덱에서 아이템과 포켓몬의 도구를 각각 1장씩 선택해서 상대에게 보여주고 패로 가져온다. 그리고 덱을 섞는다.",
            },
            {
                "title": "공식 룰 Q&A: 이상한 사탕 진화 타이밍 및 연옥 지배",
                "card_name_en": "",
                "source_type": "ruling",
                "chunk_type": "ruling",
                "hp": 0,
                "supertype": "",
                "subtypes": "",
                "regulation_mark": "",
                "legal_standard": "",
                "legal_expanded": "",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0294,
                "content": "이상한 사탕은 자신의 첫 번째 차례와 방금 벤치/배틀필드에 낸 기본 포켓몬에는 사용할 수 없습니다. 자신의 2번째 차례 이후 파이리 위에 리자몽 ex를 직접 올리면 진화로 취급되어 특성 '연옥 지배'가 정상 발동하며, 이 에너지 부착은 턴당 1회 수동 부착과 별개입니다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- **페퍼**[3]로 **이상한 사탕**[2]을 서치해 파이리를 즉시 **리자몽 ex**[1]로 진화시키면 특성 **연옥 지배**로 덱에서 기본 불꽃 에너지 3장을 바로 가속해 공격할 수 있습니다.\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **리자몽 ex** (`HP 330 / Tera Stage 2 / Reg G`)[1]: 진화 시 발동하는 **연옥 지배**로 자기 자신과 벤치 어태커에게 불꽃 에너지 3장을 분배하고, 후반 프라이즈가 줄어들수록 **버닝 다크**의 화력이 폭발합니다.\n"
            "- **이상한 사탕** (`Item / Reg G`)[2]: 1진화 리자드를 거치지 않고 2턴째에 바로 2진화로 올려 템포를 확보합니다.\n"
            "- **페퍼** (`Supporter / Reg G`)[3]: **이상한 사탕**과 함께 포켓몬의 도구까지 1장씩 확정 서치해 2턴 진화 확률을 크게 높여줍니다.\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- **이상한 사탕**은 선공·후공 모두 자신의 첫 번째 차례나 그 턴에 새로 낸 기본 포켓몬에게는 사용할 수 없습니다[2][4].\n"
            "- **연옥 지배**로 붙이는 에너지는 특성 효과이므로 턴당 1회 패에서 손으로 붙이는 에너지 부착과 별도로 처리되며, 버닝 다크 요구 에너지를 즉시 채울 수 있습니다[1][4]."
        ),
        "actual_fallback": False,
        "route": "vectorstore",
    },
    ":violet[:material/account_tree:] 드래펄트 ex 메타 + 테라스탈 룰": {
        "question": "최근 포켓몬 TCG 메타에서 드래펄트 ex 채용 추세와 테라스탈 벤치 데미지 카운터 판정 주의점 알려줘",
        "elapsed_sec": 1.8,
        "path_summary": (
            "데모 리플레이 · 경로: `route(hybrid) → hybrid_retrieve → grade(yes) → generate` · "
            "재검색: `0`회 · 지연: `1800.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`hybrid`)",
                "detail": "**선택 사유:** 최신 스탠다드 메타 채용 추세(웹)와 테라스탈 벤치 데미지 카운터 룰 판정(로컬 DB/재정)을 함께 요구하는 복합 질의입니다.\n\n**검색 질의:** `포켓몬 카드 스탠다드 드래펄트 ex 메타 테라스탈 벤치 데미지 카운터`",
            },
            {
                "label": "병렬 하이브리드 검색 #1 (DB 2건 + 웹 1건)",
                "detail": "**질의:** `포켓몬 카드 스탠다드 드래펄트 ex 메타 테라스탈 벤치 데미지 카운터`",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `3/3`건\n\n**사유:** 드래펄트 ex 기술 텍스트, 테라스탈 벤치 데미지 vs 데미지 카운터 룰, 메타 동향이 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 3건)",
                "detail": "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "드래펄트 ex (Dragapult ex)",
                "card_name_en": "Dragapult ex",
                "source_type": "card",
                "chunk_type": "summary",
                "hp": 320,
                "supertype": "Pokémon",
                "subtypes": "Stage 2, ex, Tera",
                "regulation_mark": "H",
                "legal_standard": "legal",
                "legal_expanded": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0341,
                "content": "[기술: 팬텀 다이브 {R}{P} 200] 데미지 카운터 6개를 상대의 벤치 포켓몬에게 원하는 대로 올린다. (테라스탈: 이 포켓몬은 벤치에 있는 한, 기술의 데미지를 받지 않는다.)",
            },
            {
                "title": "공식 룰 Q&A: 테라스탈 벤치 면역 vs 데미지 카운터 올리기",
                "card_name_en": "",
                "source_type": "ruling",
                "chunk_type": "ruling",
                "hp": 0,
                "supertype": "",
                "subtypes": "",
                "regulation_mark": "",
                "legal_standard": "",
                "legal_expanded": "",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0315,
                "content": "테라스탈(Tera) 포켓몬은 벤치에 있을 때 기술의 '데미지(Damage)'를 받지 않지만, 드래펄트 ex의 '팬텀 다이브'처럼 '데미지 카운터를 올린다(put damage counters)'는 기술의 효과는 데미지가 아니므로 테라스탈 벤치 포켓몬에게도 정상적으로 올라갑니다.",
            },
            {
                "title": "스탠다드 메타 드래펄트 ex 동향 (데모 스냅샷)",
                "card_name_en": "",
                "source_type": "web",
                "chunk_type": "web_meta",
                "hp": 0,
                "supertype": "",
                "subtypes": "",
                "regulation_mark": "",
                "legal_standard": "",
                "legal_expanded": "",
                "image_url": "",
                "url": "https://limitlesstcg.com/",
                "rrf_score": None,
                "content": "[웹 메타 검색] 스탠다드 환경에서 드래펄트 ex는 야느와르몽(Dusknoir)과 결합해 데미지 카운터를 누적시켜 다중 프라이즈를 한 턴에 쓸어 담는 최상위 티어 덱으로 채용되고 있습니다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- **드래펄트 ex**[1]는 **팬텀 다이브**의 벤치 데미지 카운터 6개 배분으로 상대 벤치의 **테라스탈** 포켓몬까지 직접 공략할 수 있어 스탠다드 최상위 티어로 활약 중입니다[3].\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **드래펄트 ex** (`HP 320 / Tera Stage 2 / Reg H`)[1]: 2에너지(불꽃+초) 200 데미지와 동시에 벤치에 데미지 카운터 6개를 분산시켜 한 턴에 복수 기절각을 만듭니다.\n"
            "- 메타에서는 **야느와르몽** 계열과 조합해 상대 벤치 HP 계산을 앞당겨 다중 프라이즈를 가져가는 운영이 주류입니다[3].\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- **테라스탈 규칙**은 벤치에서 *기술의 데미지(Damage)*만 차단하며, **데미지 카운터를 올리는 효과**는 데미지가 아니라 기술의 부가 효과이므로 테라스탈 벤치 포켓몬(예: 벤치의 리자몽 ex)에게도 그대로 데미지 카운터가 올라갑니다[1][2]."
        ),
        "actual_fallback": False,
        "route": "hybrid",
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
                "detail": "**선택 사유:** 유희왕 OCG/TCG(하루 우라라, 무덤의 지명자) 질의로 현재 활성화된 포켓몬 TCG 도메인 외입니다.\n\n**검색 질의:** `유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘`",
            },
            {
                "label": "안전 종료 (도메인 외 조기 차단)",
                "detail": "**종료 사유:** 포켓몬 TCG 도메인 외 질의로 판별되어 검색 및 답변 생성을 생략했습니다.",
            },
        ],
        "docs": [],
        "answer": (
            "### ⚠️ 근거 부족으로 인한 안전 종료\n"
            "이 에이전트는 **포켓몬 TCG (Pokémon TCG)** 전용 덱 빌딩·공식 재정 코치입니다.\n"
            "Router가 도메인 외 질문으로 조기 판별하여 불필요한 검색 및 추측(환각)을 차단하고 안전하게 종료했습니다.\n\n"
            "- **원문 질문**: 유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘\n"
            "- **조기 차단 사유**: 유희왕 OCG/TCG 관련 질의로 현재 선택된 포켓몬 TCG 도메인 외입니다.\n"
            "- **재검색 시도**: `0 / 2`회 (비용 절감 조기 종료)\n\n"
            "**안내**\n"
            "- 유희왕을 질문하시려면 사이드바 상단에서 **유희왕 OCG/TCG** 모드로 전환해 주세요.\n"
            "- 현재 모드에서는 포켓몬 카드 특성/기술, 덱 시너지, 테라스탈/ACE SPEC/선공 1턴 룰, 스탠다드 메타에 대해 질문해 주세요."
        ),
        "actual_fallback": True,
        "route": "out_of_domain",
    },
}

POKEMON_PROFILE = GameProfile(
    game_id="pokemon",
    display_name="포켓몬 TCG AI 코치",
    short_label="포켓몬 TCG",
    icon=":material/stars:",
    subtitle="포켓몬 카드 게임(Pokémon TCG) 덱 시너지 & 공식 룰 코치",
    chat_placeholder="포켓몬 카드 덱 시너지, 테라스탈/선공 1턴 룰, 스탠다드 메타를 질문해 보세요...",
    live_api_name="TCGdex",
    live_api_label="TCGdex 실시간 카드 조회 보강",
    live_api_help="로컬 DB 결과가 부족할 때 Stage 3에서 TCGdex API를 온디맨드로 조회해 보강합니다.",
    collection_name="pokemon_tcg_knowledge",
    raw_subdir="pokemon",
    eval_subdir="pokemon",
    system_prompt=POKEMON_SYSTEM_PROMPT,
    router_prompt=POKEMON_ROUTER_SYSTEM_PROMPT,
    grader_prompt=POKEMON_GRADER_SYSTEM_PROMPT,
    judge_prompt=POKEMON_JUDGE_SYSTEM_PROMPT,
    rewrite_role_desc=(
        "당신은 포켓몬 카드 게임(Pokémon TCG) 검색 질의 재작성 전문가(Query Rewriter)입니다.\n"
        "유저의 은어나 줄임말이 포함된 질문을 벡터 DB(포켓몬 카드 공식 텍스트·공식 룰 Q&A) 또는 "
        "웹 메타 검색에서 정확히 검색되도록 공식 용어 중심의 검색 질의로 변환하세요."
    ),
    rewrite_rules_hint=(
        "[부족한 관점]을 보완할 수 있도록 공식 카드 텍스트 표현(예: 기본 포켓몬 진화, 데미지 카운터를 올린다, "
        "ACE SPEC 1장 제한, 서포트/에너지 가속 등) 또는 명확한 포맷/레귤레이션(Standard/G·H·I) 키워드를 포함하세요."
    ),
    fallback_game_label="포켓몬 TCG (Pokémon TCG)",
    fallback_hint_examples="포켓몬 공식 카드명 또는 텍스트 표현(예: `이상한 사탕`, `데미지 카운터`, `테라스탈`, `ACE SPEC`)",
    fallback_collect_hint="TCGdex 카드 수집",
    slang_glossary=POKEMON_SLANG_GLOSSARY,
    card_aliases=POKEMON_KR_TO_EN_ALIASES,
    starter_suggestions=POKEMON_STARTER_SUGGESTIONS,
    demo_scenarios=POKEMON_DEMO_SCENARIOS,
)
