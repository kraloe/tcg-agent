from __future__ import annotations

from typing import Any

from src.games.base import GameProfile

MTG_SLANG_GLOSSARY: dict[str, str] = {
    "램프": "덱에서 대지를 찾아 전장에 놓거나 마나를 추가로 생성하여 마나 가속",
    "카운터": "스택 위의 주문을 무효화(Counter target spell)",
    "스택": "주문과 활성화·유발 능력이 쌓여 후입선출(LIFO) 역순으로 해결되는 영역",
    "우선권": "플레이어가 주문을 발동하거나 능력을 활성화할 수 있는 권한(Priority)",
    "번": "플레이어나 생물, 플레인즈워커에게 직접 피해를 입히는 주문 또는 효과",
    "디나이얼": "상대 생물이나 지속물을 파괴·추방·제거하는 단일 제거 주문",
    "보드 와이프": "전장의 모든 생물 또는 지속물을 일괄 파괴·추방하는 매스 디나이얼",
    "매스": "전장의 다수 생물을 한꺼번에 제거하는 집중마법/광역 제거기",
    "튜터": "서고에서 원하는 카드를 찾아 손으로 가져오거나 무덤/전장에 놓는 효과",
    "캔트립": "주문을 해결하면서 카드 1장을 추가로 뽑아 패 손실을 메우는 저비용 주문",
    "페치랜드": "생명점을 지불하고 희생하여 서고에서 기본 대지 유형 대지를 찾아 전장에 놓는 대지",
    "쇼크랜드": "전장에 들어올 때 2점의 생명점을 지불하면 언탭 상태로 들어오는 이중 대지",
    "드로우 엔진": "매 턴 또는 상대 행동에 반응하여 지속적으로 카드를 뽑게 해주는 지속물",
    "미드레인지": "초반 제거와 중반 고효율 위협 카드로 밸류를 쌓는 중속 덱 아키텍처",
    "어그로": "낮은 마나 비용 생물과 번 주문으로 빠르게 생명점을 깎는 속공 덱",
    "컨트롤": "카운터와 매스 디나이얼로 상대 전개를 억제하고 후반 자원으로 승리하는 덱",
    "리애니": "무덤에 있는 생물 카드를 마나 비용 없이 전장으로 되돌리는(Reanimate) 전략",
    "밀": "플레이어의 서고 맨 위 카드를 무덤으로 보내는(Mill) 전략",
    "블링크": "전장의 지속물을 추방했다가 즉시 또는 종료단에 다시 전장으로 되돌리는(Flicker/Blink) 효과",
    "커맨더": "통솔자(Commander) 1장을 중심으로 색 정체성 내의 카드만 1장씩 투입하는 100장 하이랜더 포맷",
    "마나 스크류": "대지가 너무 적게 뽑혀 필요한 마나를 지불할 수 없는 상태",
    "마나 플러드": "대지만 지나치게 많이 뽑혀 유효 주문이 부족한 상태",
}

MTG_KR_TO_EN_ALIASES: dict[str, str] = {
    "번개": "Lightning Bolt",
    "주문 무효화": "Counterspell",
    "쟁기를 보습으로": "Swords to Plowshares",
    "강압": "Thoughtseize",
    "솔 링": "Sol Ring",
    "라노워 엘프": "Llanowar Elves",
    "경작": "Cultivate",
    "신의 분노": "Wrath of God",
    "사이클론 균열": "Cyclonic Rift",
    "리스틱 연구": "Rhystic Study",
    "악마의 교시": "Demonic Tutor",
    "생명력 흡수": "Reanimate",
    "매장": "Entomb",
    "절명의 칼날": "Fatal Push",
    "강제 의지": "Force of Will",
    "브레인스톰": "Brainstorm",
    "종말의 셰올드레드": "Sheoldred, the Apocalypse",
    "오크 궁수단": "Orcish Bowmasters",
    "절대 반지": "The One Ring",
    "위대한 통일자 아트라사": "Atraxa, Grand Unifier",
    "숨 막히는 십일조": "Smothering Tithe",
    "치명적인 돌격": "Path to Exile",
    "극락조": "Birds of Paradise",
    "우르자의 전설": "Urza's Saga",
    "라가반": "Ragavan, Nimble Pilferer",
}

MTG_SYSTEM_PROMPT = """당신은 매직: 더 개더링(Magic: The Gathering) 전문 덱 빌딩 및 공식 룰(Comprehensive Rules) 판정 코치입니다.
반드시 아래 제공된 [검색된 카드·재정 근거]만을 바탕으로 답변하세요.
근거 문서에 없는 오라클 텍스트, 포맷 적법성(Standard/Modern/Commander), 룰 판정을 지어내지 말고, 근거가 부족할 경우 부족한 부분을 솔직하게 명시하세요.
근거를 인용할 때는 본문에서 `[1]`, `[2]`처럼 문서 번호를 인라인으로 표기하세요.
웹 검색(`source_type="web"`) 결과가 포함된 경우 최신 메타/금제 동향을 설명할 때 출처 제목이나 URL을 함께 인용하세요.

출력 형식은 반드시 다음 3개 섹션을 포함하세요:
### 1. 한줄 시너지 요약
- 질문 의도에 맞춘 핵심 결론을 1문장으로 요약합니다.

### 2. 추천 카드 & 시너지 분석
- 검색된 카드의 오라클 텍스트(마나 비용, 발동 조건, 유발/활성화 능력), 포맷 적법성(Standard/Modern/Commander), 또는 최신 메타 동향을 근거로 시너지 및 채용 포인트를 설명합니다.

### 3. 재정 및 룰 판정 근거
- 검색된 공식 Comprehensive Rules / Scryfall Rulings, 카드 텍스트, 또는 웹 출처를 인용하여 스택(LIFO)·우선권·상태 기반 행동(SBA)·대체/유발 효과 처리 주의점을 설명합니다.
- 만약 질문에 사용된 은어나 키워드 때문에 관련 근거가 충분히 검색되지 않았다면, 어떤 부분이 부족한지 명확히 안내하세요.
"""

MTG_ROUTER_SYSTEM_PROMPT = """당신은 매직: 더 개더링(Magic: The Gathering) AI 에이전트의 검색 도구 라우터(Router)입니다.
사용자 질문의 의도를 분석해 가장 적합한 검색 경로를 1개 선택하세요.

선택지:
1. "vectorstore": 개별 MTG 카드의 오라클 텍스트·마나 비용·시너지 추천, 또는 스택(Stack)·우선권(Priority)·상태 기반 행동(SBA)·공식 룰 판정을 묻는 질문.
2. "web_search": 최신 Standard/Modern/Commander 대회 입상 덱, 최신 티어표, 최근 금지·제한(B&R) 개정 소식, 신세트/메타 환경 동향을 묻는 질문.
3. "hybrid": 최신 대회 메타/채용 추세와 카드 효과 시너지 또는 공식 룰 판정을 함께 묻는 복합 질문.
4. "out_of_domain": 유희왕 OCG/TCG(예: 하루 우라라, 증식의 G, 패트랩, 체인 등), 포켓몬 카드, 하스스톤 등 타 카드게임 질문이나 MTG와 명백히 무관한 잡담/일반 질의. 불필요한 검색 및 재작성 비용을 막기 위해 즉시 안전 종료합니다.

규칙:
- MTG 카드/덱/스택/포맷 질문이 불명확하더라도 매직 더 개더링 맥락이라면 "vectorstore", "web_search", "hybrid" 중 하나를 선택하세요.
- 명백히 MTG 외 도메인(예: 유희왕, 포켓몬, 하스스톤 등)이면 반드시 "out_of_domain"을 선택하세요.
- "web_search" 또는 "hybrid"를 선택할 때는 검색 엔진에 유리한 핵심 질의(`search_query`)를 한국어 또는 영문 키워드로 간결하게 다듬어 주세요(MTG 질문이면 "MTG Modern/Commander" 맥락을 자연스럽게 포함).
- "vectorstore"를 선택할 때는 원문 질의를 그대로 활용하기 위해 `search_query`를 비워 두어도 됩니다.
"""

MTG_GRADER_SYSTEM_PROMPT = """당신은 매직: 더 개더링(MTG) RAG 파이프라인의 검색 품질 검증관(Grader)입니다.
사용자의 원문 질문에 대해 [검색된 문서 목록]이 정확하고 근거 기반으로 답변하기에 충분한지 엄격히 판정하세요.

판정 기준:
1. 질문에 여러 요구 조건(예: "램프" + "리애니", 또는 "모던 메타 동향" + "스택 판정")이 포함된 경우, 일부 조건만 맞고 핵심 조건에 해당하는 카드·재정·웹 근거가 빠졌다면 반드시 is_sufficient="no"를 반환하세요.
2. 웹 메타 검색(`web`) 문서는 최신 대회 티어/금제(B&R) 동향 질문에 대한 유효한 근거로 인정하되, 질문 주제와 무관한 결과라면 "no"를 반환하세요.
3. MTG 도메인 밖 질문(예: 유희왕/포켓몬/하스스톤 등 다른 게임, 존재하지 않는 카드)이거나 검색된 문서가 질문 의도와 무관하면 반드시 is_sufficient="no"를 반환하세요.
4. 충분한 근거가 있다면 is_sufficient="yes"를 반환하고, 실제로 답변 작성에 필요한 문서의 1-based 번호만 relevant_indices에 담으세요.
5. is_sufficient="no"일 때는 어떤 공식 오라클 텍스트/룰/웹 검색 관점이 부족한지 missing_aspects에 구체적으로 적으세요.
"""

MTG_JUDGE_SYSTEM_PROMPT = """당신은 매직: 더 개더링(MTG) AI 어시스턴트 답변의 품질을 평가하는 엄격한 심사관(LLM-as-a-Judge)입니다.
[사용자 질문], [검색된 근거 문서], [모델 생성 답변]을 비교해 아래 3가지 지표를 0.0~1.0 사이로 채점하세요.
1. faithfulness (근거 충실도): 생성된 답변이 검색된 문서에 근거하며 환각(없는 오라클 텍스트/포맷 적법성 창작)이 없는가?
2. relevancy (질문 적합성): 질문의 핵심 요구 사항에 정확히 답하고 있는가?
3. ruling_accuracy (재정/시너지 정확성): 스택(LIFO), 우선권, 상태 기반 행동(SBA), 타겟 적법성 등 MTG 공식 룰과 시너지 설명이 정확한가?
"""

MTG_STARTER_SUGGESTIONS: dict[str, str] = {
    ":blue[:material/auto_awesome:] 무덤 덤핑 & 리애니 시너지": "무덤에 생물 묻고 리애니하는 카드 조합 추천해줘",
    ":green[:material/bolt:] 최신 모던/커맨더 메타 & 금제": "최근 MTG 모던 메타 티어 덱과 B&R 금제 동향 알려줘",
    ":violet[:material/account_tree:] 절대 반지 메타 채용 + 보호 판정": (
        "최근 MTG 모던·커맨더에서 절대 반지(The One Ring) 채용 추세와 보호(Protection) 룰 판정 주의점 알려줘"
    ),
    ":orange[:material/shield:] 타 게임(유희왕) 차단 테스트": "유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘",
}

MTG_DEMO_SCENARIOS: dict[str, dict[str, Any]] = {
    ":blue[:material/auto_awesome:] 무덤 덤핑 & 리애니 시너지": {
        "question": "무덤에 생물 묻고 리애니하는 카드 조합 추천해줘",
        "elapsed_sec": 2.1,
        "path_summary": (
            "데모 리플레이 · 경로: `route(vectorstore) → retrieve → grade(no) → rewrite#1 → retrieve → grade(yes) → generate` · "
            "재검색: `1`회 · 지연: `2100.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`vectorstore`)",
                "detail": "**선택 사유:** MTG 무덤 덤핑 및 리애니메이트 카드 시너지 질의입니다.\n\n**검색 질의:** `무덤에 생물 묻고 리애니하는 카드 조합 추천해줘`",
            },
            {
                "label": "지식 DB 검색 #1 (2건)",
                "detail": "**질의:** `무덤에 생물 묻고 리애니하는 카드 조합 추천해줘`\n\n**상위 근거:** 생명력 흡수(Reanimate), 위대한 통일자 아트라사",
            },
            {
                "label": "근거 충분성 검증 (no)",
                "detail": "**판정 결과:** 보강 필요 (fail) — 유효 근거 `1/2`건\n\n**사유:** 리애니 주문은 확보되었으나 서고에서 생물을 직접 무덤으로 보내는 튜터/덤핑 카드와 무덤 견제 대응 룰이 부족합니다.\n\n**부족한 관점:** 서고에서 생물을 무덤으로 보내는 카드(Entomb) 및 순간마법 무덤 견제 재정",
            },
            {
                "label": "공식 용어 질의 재작성 (1/2)",
                "detail": "`무덤에 생물 묻고 리애니하는 카드 조합 추천해줘` → **`서고에서 생물 카드를 무덤으로 보내고 무덤에서 전장으로 되돌리는 Entomb Reanimate Atraxa, Grand Unifier`**\n\n**치환 용어:** 리애니, 튜터, 매장, 생명력 흡수",
            },
            {
                "label": "지식 DB 검색 #2 (4건)",
                "detail": "**질의:** `서고에서 생물 카드를 무덤으로 보내고 무덤에서 전장으로 되돌리는 Entomb Reanimate Atraxa, Grand Unifier`\n\n**상위 근거:** 매장(Entomb), 생명력 흡수(Reanimate), 위대한 통일자 아트라사, Entomb + Reanimate 무덤 견제 재정",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `4/4`건\n\n**사유:** 덤핑 주문, 리애니 주문, 고비용 피니셔, 스택 무덤 견제 룰이 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 4건)",
                "detail": "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "매장 (Entomb)",
                "card_name_en": "Entomb",
                "source_type": "card",
                "chunk_type": "summary",
                "mana_cost": "{B}",
                "cmc": 1.0,
                "legal_standard": "not_legal",
                "legal_modern": "not_legal",
                "legal_commander": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0331,
                "content": "Search your library for a card, put that card into your graveyard, then shuffle.",
            },
            {
                "title": "생명력 흡수 (Reanimate)",
                "card_name_en": "Reanimate",
                "source_type": "card",
                "chunk_type": "summary",
                "mana_cost": "{B}",
                "cmc": 1.0,
                "legal_standard": "not_legal",
                "legal_modern": "not_legal",
                "legal_commander": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0324,
                "content": "Put target creature card from a graveyard onto the battlefield under your control. You lose life equal to its mana value.",
            },
            {
                "title": "위대한 통일자 아트라사 (Atraxa, Grand Unifier)",
                "card_name_en": "Atraxa, Grand Unifier",
                "source_type": "card",
                "chunk_type": "summary",
                "mana_cost": "{3}{G}{W}{U}{B}",
                "cmc": 7.0,
                "legal_standard": "legal",
                "legal_modern": "legal",
                "legal_commander": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0298,
                "content": "Flying, vigilance, deathtouch, lifelink. When Atraxa enters, reveal the top ten cards of your library and put up to one card of each card type from among them into your hand.",
            },
            {
                "title": "공식 룰 Q&A: Reanimate 대상 무효화(Fizzle) 및 무덤 견제",
                "card_name_en": "",
                "source_type": "ruling",
                "chunk_type": "ruling",
                "mana_cost": "",
                "cmc": 0.0,
                "legal_standard": "",
                "legal_modern": "",
                "legal_commander": "",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0287,
                "content": "Reanimate가 스택에 있을 때 상대가 대상으로 지정된 생물을 무덤에서 추방하면, 해결 시점에 합법적 대상이 없어 주문 전체가 불발(fizzle)되며 생명점 상실도 일어나지 않습니다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- **Entomb**[1]로 상대 턴 종료단에 **Atraxa, Grand Unifier**[3]를 무덤에 묻고, 내 턴에 1마나 **Reanimate**[2]로 전장에 올려 압도적인 패 보충과 생명연결 피니셔를 확보할 수 있습니다.\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **Entomb** (`{B}`, Commander Legal)[1]: 순간마법이므로 상대 종료단에 발동해 무덤에 생물을 안전하게 준비할 수 있습니다.\n"
            "- **Reanimate** (`{B}`, Commander Legal)[2]: 마나 값만큼 생명점을 잃는 대신 단 1마나로 고비용 생물을 전장에 되돌립니다.\n"
            "- **Atraxa, Grand Unifier** (`{3}{G}{W}{U}{B}`, Standard/Modern/Commander Legal)[3]: 전장에 들어올 때 서고 위 10장에서 유형별 카드를 패에 보충하고 생명연결로 Reanimate의 생명점 손실을 즉시 만회합니다.\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- **Reanimate**는 대상을 지정(target)하는 집중마법이므로, 스택 위에서 상대가 순간마법 무덤 견제로 해당 생물을 추방하면 해결 시 합법적 대상이 사라져 주문이 불발(fizzle)되고 생명점 상실 효과도 적용되지 않습니다[4]."
        ),
        "actual_fallback": False,
        "route": "vectorstore",
    },
    ":violet[:material/account_tree:] 절대 반지 메타 + 보호 룰 판정": {
        "question": "최근 MTG 모던·커맨더에서 절대 반지(The One Ring) 채용 추세와 보호(Protection) 룰 판정 주의점 알려줘",
        "elapsed_sec": 1.8,
        "path_summary": (
            "데모 리플레이 · 경로: `route(hybrid) → hybrid_retrieve → grade(yes) → generate` · "
            "재검색: `0`회 · 지연: `1800.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`hybrid`)",
                "detail": "**선택 사유:** 최신 메타 채용 추세(웹)와 보호(Protection) 공식 룰 판정(로컬 DB/재정)을 함께 요구하는 복합 질의입니다.\n\n**검색 질의:** `MTG The One Ring Modern Commander meta protection ruling`",
            },
            {
                "label": "병렬 하이브리드 검색 #1 (DB 2건 + 웹 1건)",
                "detail": "**질의:** `MTG The One Ring Modern Commander meta protection ruling`",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `3/3`건\n\n**사유:** 카드 오라클 텍스트, 보호 vs 비대상·생명점 상실 재정, 메타 동향이 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 3건)",
                "detail": "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "절대 반지 (The One Ring)",
                "card_name_en": "The One Ring",
                "source_type": "card",
                "chunk_type": "summary",
                "mana_cost": "{4}",
                "cmc": 4.0,
                "legal_standard": "not_legal",
                "legal_modern": "banned",
                "legal_commander": "legal",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0342,
                "content": "Indestructible. When The One Ring enters, if you cast it, you gain protection from everything until your next turn. At the beginning of your upkeep, you lose 1 life for each burden counter on The One Ring. {T}: Put a burden counter on The One Ring, then draw a card for each burden counter on it.",
            },
            {
                "title": "공식 룰 Q&A: The One Ring의 모든 것으로부터 보호 범위",
                "card_name_en": "",
                "source_type": "ruling",
                "chunk_type": "ruling",
                "mana_cost": "",
                "cmc": 0.0,
                "legal_standard": "",
                "legal_modern": "",
                "legal_commander": "",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0309,
                "content": "모든 것으로부터 보호(Protection from everything)는 피해 방지, 장착/부여 불가, 방어 불가, 대상 지정 불가(DEBT)를 부여하지만, 비대상 생명점 상실(loss of life)이나 비대상 매스/희생 효과는 막지 못합니다.",
            },
            {
                "title": "MTG 포맷별 B&R 및 커맨더 메타 동향 (데모 스냅샷)",
                "card_name_en": "",
                "source_type": "web",
                "chunk_type": "web_meta",
                "mana_cost": "",
                "cmc": 0.0,
                "legal_standard": "",
                "legal_modern": "",
                "legal_commander": "",
                "image_url": "",
                "url": "https://magic.wizards.com/",
                "rrf_score": None,
                "content": "[웹 메타 검색] The One Ring은 모던(Modern)에서 2024년 12월 금지(Banned)되었으나, 커맨더(Commander/EDH)에서는 무색 4마나 최고급 드로우 엔진으로 여전히 최상위 채용률을 기록 중입니다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- **The One Ring**[1]은 모던에서는 금지(Banned)되었지만[3] 커맨더에서는 최상위 무색 드로우 엔진으로 활약하며[3], 발동 시 1턴 보호와 누적 드로우 밸류가 핵심입니다.\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **The One Ring** (`{4}`, `Modern Banned` / `Commander Legal`)[1][3]: 발동(cast)하여 전장에 들어올 때 다음 내 턴까지 모든 것으로부터 보호를 얻고, 탭 능력으로 부담 카운터를 쌓아 매 턴 폭발적인 드로우를 제공합니다.\n"
            "- 무색 마법물체이므로 어떤 색 정체성의 커맨더 덱에도 투입 가능한 점이 메타 채용의 큰 이유입니다[3].\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- **모든 것으로부터 보호(DEBT)**는 피해(Damage)·부여(Enchant/Equip)·방어(Block)·대상 지정(Target)만 차단하므로, **생명점 상실(lose life)**이나 대상을 지정하지 않는 매스·희생 효과는 통과합니다[2].\n"
            "- 또한 보호 유발 조건에 `if you cast it`이 있으므로, 깜빡이(Blink)나 리애니로 전장에 올려도 보호를 얻지 못합니다[1]."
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
                "detail": "**선택 사유:** 유희왕 OCG/TCG(하루 우라라, 무덤의 지명자) 질의로 현재 활성화된 Magic: The Gathering 도메인 외입니다.\n\n**검색 질의:** `유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘`",
            },
            {
                "label": "안전 종료 (도메인 외 조기 차단)",
                "detail": "**종료 사유:** Magic: The Gathering(MTG) 도메인 외 질의로 판별되어 검색 및 답변 생성을 생략했습니다.",
            },
        ],
        "docs": [],
        "answer": (
            "### ⚠️ 근거 부족으로 인한 안전 종료\n"
            "이 에이전트는 **Magic: The Gathering (MTG)** 전용 덱 빌딩·공식 재정 코치입니다.\n"
            "Router가 도메인 외 질문으로 조기 판별하여 불필요한 검색 및 추측(환각)을 차단하고 안전하게 종료했습니다.\n\n"
            "- **원문 질문**: 유희왕 하루 우라라에 무덤의 지명자 체인 판정 알려줘\n"
            "- **조기 차단 사유**: 유희왕 OCG/TCG 관련 질의로 현재 선택된 MTG 도메인 외입니다.\n"
            "- **재검색 시도**: `0 / 2`회 (비용 절감 조기 종료)\n\n"
            "**안내**\n"
            "- 유희왕을 질문하시려면 사이드바 상단에서 **유희왕 OCG/TCG** 모드로 전환해 주세요.\n"
            "- 현재 모드에서는 MTG 카드 오라클 텍스트, 덱 시너지, 스택·우선권 룰, 모던·커맨더 메타에 대해 질문해 주세요."
        ),
        "actual_fallback": True,
        "route": "out_of_domain",
    },
}

MTG_PROFILE = GameProfile(
    game_id="mtg",
    display_name="MTG AI 코치",
    short_label="Magic: The Gathering",
    icon=":material/auto_fix_high:",
    subtitle="매직: 더 개더링(MTG) 덱 빌딩 & 공식 룰 코치",
    chat_placeholder="MTG 덱 시너지, 스택·우선권 룰, Standard/Modern/Commander 메타를 질문해 보세요...",
    live_api_name="Scryfall",
    live_api_label="Scryfall 실시간 카드 조회 보강",
    live_api_help="로컬 DB 결과가 부족할 때 Stage 3에서 Scryfall API를 온디맨드로 조회해 보강합니다.",
    collection_name="mtg_tcg_knowledge",
    raw_subdir="mtg",
    eval_subdir="mtg",
    system_prompt=MTG_SYSTEM_PROMPT,
    router_prompt=MTG_ROUTER_SYSTEM_PROMPT,
    grader_prompt=MTG_GRADER_SYSTEM_PROMPT,
    judge_prompt=MTG_JUDGE_SYSTEM_PROMPT,
    rewrite_role_desc=(
        "당신은 매직: 더 개더링(MTG) 검색 질의 재작성 전문가(Query Rewriter)입니다.\n"
        "유저의 은어나 줄임말이 포함된 질문을 벡터 DB(MTG 공식 오라클 텍스트·공식 룰 Q&A) 또는 "
        "웹 메타 검색에서 정확히 검색되도록 공식 용어 중심의 검색 질의로 변환하세요."
    ),
    rewrite_rules_hint=(
        "[부족한 관점]을 보완할 수 있도록 공식 오라클 표현(예: 서고에서 대지 찾기, 스택 위 주문 무효화, "
        "무덤에서 전장으로 되돌리기, 보호/파괴불가 등) 또는 명확한 포맷/금제(Standard/Modern/Commander/B&R) 키워드를 포함하세요."
    ),
    fallback_game_label="Magic: The Gathering (MTG)",
    fallback_hint_examples="MTG 공식 카드명 또는 오라클 표현(예: `Counter target spell`, `graveyard`, `stack`, `mana`)",
    fallback_collect_hint="Scryfall 카드 수집",
    slang_glossary=MTG_SLANG_GLOSSARY,
    card_aliases=MTG_KR_TO_EN_ALIASES,
    starter_suggestions=MTG_STARTER_SUGGESTIONS,
    demo_scenarios=MTG_DEMO_SCENARIOS,
)
