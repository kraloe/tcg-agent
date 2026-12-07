from __future__ import annotations

from copy import deepcopy
from typing import Any

DEMO_SCENARIOS: dict[str, dict[str, Any]] = {
    ":blue[:material/auto_awesome:] 패트랩 케어 & 무덤 부활": {
        "question": "패트랩 케어용 무덤 부활 카드 추천해줘",
        "elapsed_sec": 2.4,
        "path_summary": (
            "데모 리플레이 · 경로: `route(vectorstore) → retrieve → grade(no) → rewrite#1 → retrieve → grade(yes) → generate` · "
            "재검색: `1`회 · 지연: `2400.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`vectorstore`)",
                "detail": "**선택 사유:** 카드 효과 시너지 및 패트랩 케어/묘지 소생 카드 추천 질의입니다.\n\n**검색 질의:** `패트랩 케어용 무덤 부활 카드 추천해줘`",
            },
            {
                "label": "지식 DB 검색 #1 (3건)",
                "detail": "**질의:** `패트랩 케어용 무덤 부활 카드 추천해줘`\n\n**상위 근거:** 죽은 자의 소생, 하루 우라라, 증식의 G",
            },
            {
                "label": "근거 충분성 검증 (no)",
                "detail": "**판정 결과:** 보강 필요 (fail) — 유효 근거 `1/3`건\n\n**사유:** 무덤 부활 카드는 찾았으나 패트랩 케어(무효화) 직접 근거가 부족합니다.\n\n**부족한 관점:** 패에서 버리고 발동하는 효과 무효화 및 묘지 제외 케어 카드",
            },
            {
                "label": "공식 용어 질의 재작성 (1/2)",
                "detail": "`패트랩 케어용 무덤 부활 카드 추천해줘` → **`묘지 몬스터 특수 소환 및 패에서 버리고 발동하는 효과 무효화 Called by the Grave Monster Reborn`**\n\n**치환 용어:** 패트랩, 케어, 무덤 부활",
            },
            {
                "label": "지식 DB 검색 #2 (4건)",
                "detail": "**질의:** `묘지 몬스터 특수 소환 및 패에서 버리고 발동하는 효과 무효화 Called by the Grave Monster Reborn`\n\n**상위 근거:** 무덤의 지명자, 죽은 자의 소생, 말살의 지명자, 하루 우라라",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `3/4`건\n\n**사유:** 패트랩 케어 카드와 묘지 특수 소환 카드의 공식 텍스트·재정이 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 3건)",
                "detail": "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "무덤의 지명자",
                "card_name_en": "Called by the Grave",
                "source_type": "card",
                "chunk_type": "summary",
                "ban_ocg": "Semi-Limited",
                "ban_tcg": "Limited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0328,
                "content": "상대 묘지의 몬스터 1장을 대상으로 하고 발동할 수 있다. 그 몬스터를 제외한다. 다음 턴의 종료시까지, 이 효과로 제외한 몬스터 및 그와 원래의 카드명이 같은 몬스터의 효과는 무효화된다.",
            },
            {
                "title": "죽은 자의 소생",
                "card_name_en": "Monster Reborn",
                "source_type": "card",
                "chunk_type": "summary",
                "ban_ocg": "Limited",
                "ban_tcg": "Limited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0312,
                "content": "자신 또는 상대 묘지의 몬스터 1장을 대상으로 하고 발동할 수 있다. 그 몬스터를 자신 필드에 특수 소환한다.",
            },
            {
                "title": "말살의 지명자",
                "card_name_en": "Crossout Designator",
                "source_type": "card",
                "chunk_type": "summary",
                "ban_ocg": "Limited",
                "ban_tcg": "Unlimited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0289,
                "content": "카드명을 1개 선언하고 발동할 수 있다. 선언한 카드와 원래의 카드명이 같은 카드 1장을 덱에서 제외한다. 이 턴의 종료시까지, 이 효과로 제외한 카드 및 그와 원래의 카드명이 같은 카드의 효과는 무효화된다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- **무덤의 지명자**[1]와 **말살의 지명자**[3]로 상대 패트랩을 무효화하면서 **죽은 자의 소생**[2]으로 묘지 자원을 안전하게 특수 소환해 전개를 이어갈 수 있습니다.\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **무덤의 지명자** (`OCG Semi-Limited` / `TCG Limited`)[1]: 상대가 패에서 묘지로 보내 발동한 `하루 우라라`, `증식의 G` 등에 체인해 묘지에서 제외하고 다음 턴 종료시까지 동일 명칭 카드의 효과를 무효화합니다.\n"
            "- **죽은 자의 소생** (`OCG Limited`)[2]: 자신 또는 상대 묘지의 몬스터 1장을 필드에 특수 소환하므로, 패트랩 케어 이후 2차 전개나 상대 에이스 탈취에 유용합니다.\n"
            "- **말살의 지명자** (`OCG Limited`)[3]: 덱에 동일 카드가 투입된 패트랩(`무한포영`, `원시생명체 니비루` 등)까지 폭넓게 케어합니다.\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- 체인은 역순으로 처리되므로, 상대 패트랩(체인 1)에 **무덤의 지명자**(체인 2)를 발동하면 지명자가 먼저 해결되어 대상 몬스터를 제외하고 체인 1의 효과를 무효화합니다[1].\n"
            "- 단, **무덤의 지명자** 효과는 *다음 턴 종료시까지* 적용되므로 자신도 동일 카드명 몬스터의 효과를 쓸 때 주의해야 합니다[1]."
        ),
        "actual_fallback": False,
        "route": "vectorstore",
    },
    ":violet[:material/account_tree:] 메타 채용 + 체인 판정": {
        "question": "최근 유희왕 OCG 메타에서 무덤의 지명자·증식의 G 채용 추세와 체인 판정 주의점 알려줘",
        "elapsed_sec": 1.9,
        "path_summary": (
            "데모 리플레이 · 경로: `route(hybrid) → hybrid_retrieve → grade(yes) → generate` · "
            "재검색: `0`회 · 지연: `1900.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`hybrid`)",
                "detail": "**선택 사유:** 최신 OCG 채용 추세(웹 메타)와 체인 판정 주의점(로컬 DB/재정)을 동시에 요구하는 복합 질의입니다.\n\n**검색 질의:** `유희왕 OCG 무덤의 지명자 증식의 G 채용 추세 체인 재정`",
            },
            {
                "label": "병렬 하이브리드 검색 #1 (DB 3건 + 웹 2건)",
                "detail": "**질의:** `유희왕 OCG 무덤의 지명자 증식의 G 채용 추세 체인 재정`",
            },
            {
                "label": "근거 충분성 검증 (yes)",
                "detail": "**판정 결과:** 충분 (pass) — 유효 근거 `4/5`건\n\n**사유:** 카드 효과·공식 체인 Q&A와 웹 메타 채용 정보가 모두 확보되었습니다.",
            },
            {
                "label": "시너지 & 룰 리포트 작성 (근거 4건)",
                "detail": "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
            },
        ],
        "docs": [
            {
                "title": "증식의 G",
                "card_name_en": 'Maxx "C"',
                "source_type": "card",
                "chunk_type": "summary",
                "ban_ocg": "Semi-Limited",
                "ban_tcg": "Forbidden",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0334,
                "content": "상대 턴에도 발동할 수 있다. 이 카드를 패에서 묘지로 보내고 발동할 수 있다. 이 턴 중 상대가 몬스터의 특수 소환에 성공할 때마다, 자신은 덱에서 1장 드로우한다.",
            },
            {
                "title": "무덤의 지명자",
                "card_name_en": "Called by the Grave",
                "source_type": "card",
                "chunk_type": "summary",
                "ban_ocg": "Semi-Limited",
                "ban_tcg": "Limited",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0321,
                "content": "상대 묘지의 몬스터 1장을 대상으로 제외하고, 다음 턴 종료시까지 그 몬스터 및 원래 카드명이 같은 몬스터의 효과를 무효화한다.",
            },
            {
                "title": "공식 체인 재정 Q&A: 하루 우라라 vs 무덤의 지명자",
                "card_name_en": "",
                "source_type": "ruling",
                "chunk_type": "ruling_qa",
                "ban_ocg": "",
                "ban_tcg": "",
                "image_url": "",
                "url": "",
                "rrf_score": 0.0298,
                "content": "체인은 역순으로 해결되므로 무덤의 지명자가 먼저 제외 처리를 완료하면 선행 체인의 패트랩 효과가 무효화됩니다.",
            },
            {
                "title": "OCG 메타 채용 동향 요약 (데모 스냅샷)",
                "card_name_en": "",
                "source_type": "web",
                "chunk_type": "web_meta",
                "ban_ocg": "",
                "ban_tcg": "",
                "image_url": "",
                "url": "https://ygorganization.com/",
                "rrf_score": None,
                "content": "[웹 메타 검색] OCG 환경에서는 준제한인 증식의 G 풀투입과 이를 견제하기 위한 하루 우라라·무덤의 지명자·말살의 지명자 패키지가 표준 슬롯으로 채용됩니다.",
            },
        ],
        "answer": (
            "### 1. 한줄 시너지 요약\n"
            "- OCG에서는 **증식의 G**[1]의 억제력이 매우 높아 대부분의 입상 덱이 **증식의 G**와 이를 차단하는 **무덤의 지명자**[2]를 준제한 상한까지 함께 채용합니다[4].\n\n"
            "### 2. 추천 카드 & 시너지 분석\n"
            "- **증식의 G** (`OCG Semi-Limited` / `TCG Forbidden`)[1]: 선·후공 모두 1:1 이상의 어드밴티지를 기대할 수 있는 핵심 메타 카드입니다.\n"
            "- **무덤의 지명자** (`OCG Semi-Limited`)[2]: 상대 **증식의 G** 발동에 체인해 전개권을 방어하는 가장 직관적인 카운터입니다[4].\n\n"
            "### 3. 재정 및 룰 판정 근거\n"
            "- **증식의 G**가 패에서 묘지로 보내져 발동했을 때 **무덤의 지명자**로 묘지의 그 카드를 제외하면 체인 역순 처리로 **증식의 G** 효과가 무효화됩니다[2][3].\n"
            "- 단, **무덤의 지명자**는 속공 마법이지만 세트하지 않은 턴의 상대 턴에는 패에서 발동할 수 없으므로 선공 세트 또는 자신 턴 케어 용도로 구분해 운용해야 합니다[2][3]."
        ),
        "actual_fallback": False,
        "route": "hybrid",
    },
    ":orange[:material/shield:] 도메인 외 환각 차단 테스트": {
        "question": "포켓몬 카드 리자몽 ex 덱 시너지 알려줘",
        "elapsed_sec": 0.4,
        "path_summary": (
            "데모 리플레이 · 경로: `route(out_of_domain) → fallback` · "
            "재검색: `0`회 · 지연: `400.0ms` · 토큰: `0` (`$0.00000`)"
        ),
        "timeline_steps": [
            {
                "label": "질의 라우팅 (`out_of_domain`)",
                "detail": "**선택 사유:** 포켓몬 카드(리자몽 ex)에 관한 질문으로 유희왕 OCG/TCG 도메인 외입니다.\n\n**검색 질의:** `포켓몬 카드 리자몽 ex 덱 시너지 알려줘`",
            },
            {
                "label": "안전 종료 (도메인 외 조기 차단)",
                "detail": "**종료 사유:** 유희왕 OCG/TCG 도메인 외 질의로 판별되어 검색 및 답변 생성을 생략했습니다.",
            },
        ],
        "docs": [],
        "answer": (
            "### ⚠️ 근거 부족으로 인한 안전 종료\n"
            "이 에이전트는 **유희왕 OCG/TCG** 전용 덱 빌딩·공식 재정 코치입니다.\n"
            "Router가 도메인 외 질문으로 조기 판별하여 불필요한 검색 및 추측(환각)을 차단하고 안전하게 종료했습니다.\n\n"
            "- **원문 질문**: 포켓몬 카드 리자몽 ex 덱 시너지 알려줘\n"
            "- **조기 차단 사유**: 포켓몬 카드 관련 질의로 유희왕 도메인 외입니다.\n"
            "- **재검색 시도**: `0 / 2`회 (비용 절감 조기 종료)\n\n"
            "**안내**\n"
            "- 유희왕 OCG/TCG 카드 효과, 덱 시너지, 공식 체인 재정, 최신 대회 메타에 대해 질문해 주세요."
        ),
        "actual_fallback": True,
        "route": "out_of_domain",
    },
}


def get_demo_scenarios(game_id: str = "yugioh") -> dict[str, dict[str, Any]]:
    """Return isolated offline demo replay scenarios for the selected TCG."""
    clean = str(game_id).strip().lower()
    if clean == "mtg":
        from src.games.mtg import MTG_DEMO_SCENARIOS

        return MTG_DEMO_SCENARIOS
    if clean == "pokemon":
        from src.games.pokemon import POKEMON_DEMO_SCENARIOS

        return POKEMON_DEMO_SCENARIOS
    if clean == "onepiece":
        from src.games.onepiece import ONEPIECE_DEMO_SCENARIOS

        return ONEPIECE_DEMO_SCENARIOS
    return DEMO_SCENARIOS


def hydrate_demo_scenario(
    scenario_key: str,
    catalog_cards: list[dict[str, Any]] | None = None,
    game_id: str = "yugioh",
) -> dict[str, Any]:
    """Return a deep copy of a demo replay scenario with `image_url` backfilled from the catalog."""
    scenarios = get_demo_scenarios(game_id)
    raw = scenarios[scenario_key]
    scenario = deepcopy(raw)
    if not catalog_cards:
        return scenario

    by_name: dict[str, str] = {}
    for card in catalog_cards:
        img = str(card.get("image_url") or "").strip()
        if not img:
            continue
        for field in ("name_kr", "name_en"):
            key = str(card.get(field) or "").strip().lower()
            if key and key not in by_name:
                by_name[key] = img

    for doc in scenario.get("docs", []):
        if doc.get("image_url"):
            continue
        for lookup in (doc.get("card_name_en"), doc.get("title")):
            key = str(lookup or "").strip().lower()
            if key and key in by_name:
                doc["image_url"] = by_name[key]
                break
    return scenario
