from __future__ import annotations

YUGIOH_SLANG_GLOSSARY: dict[str, str] = {
    "패트랩": "패에서 버리고 또는 묘지로 보내고 발동하는 몬스터 효과 / 패에서 발동하는 함정",
    "케어": "상대 카드의 효과 무효화 또는 발동 차단",
    "무덤 부활": "묘지의 몬스터를 특수 소환",
    "무덤": "묘지",
    "퍼미션": "카드의 발동 또는 효과를 무효로 한다",
    "서치": "덱에서 카드를 패에 넣는다",
    "덤핑": "덱에서 카드를 묘지로 보낸다",
    "바운스": "필드의 카드를 패 또는 덱으로 되돌린다",
    "초동": "일반 소환 또는 특수 소환 시 덱에서 카드를 패에 넣거나 특수 소환하여 전개를 시작하는 카드",
    "견제": "상대 턴에도 발동할 수 있는 방해·제외·파괴·무효 효과",
    "돌파": "상대 필드의 앞면 표시 몬스터 효과 무효화 또는 필드 카드 파괴",
    "프리체인": "상대 턴에도 발동할 수 있다",
    "대상 내성": "효과의 대상으로 할 수 없다",
    "파괴 내성": "상대의 효과로는 파괴되지 않는다",
    "착지점": "증식의 G 등 견제 하에서 최소한의 특수 소환으로 필드에 남길 수 있는 몬스터",
    "호감패": "덱에 반드시 투입해야 하지만 패에 잡히면 전개에 방해가 되는 카드",
    "패말림": "초동 카드가 없어 전개를 시작할 수 없는 패 상태",
    "엔드 보드": "선공 전개 종료 후 필드에 구축한 최종 견제 몬스터 및 마법/함정 배치",
    "체인 꼬기": "동시 발동 유발 효과의 체인 순서를 조정하여 하루 우라라 등 상대 체인을 회피",
    "타이밍을 놓치다": "~할 수 있다(임의 효과)가 체인 2 이후의 처리로 인해 발동 조건을 상실",
    "비대상 제외": "대상을 지정하지 않고 필드의 카드를 제외하는 효과",
    "영속": "체인 블록을 만들지 않고 앞면 표시로 존재하는 한 계속 적용되는 효과",
}

KR_TO_EN_CARD_ALIASES: dict[str, str] = {
    "무덤의 지명자": "Called by the Grave",
    "말살의 지명자": "Crossout Designator",
    "하루 우라라": "Ash Blossom & Joyous Spring",
    "증식의 G": 'Maxx "C"',
    "무한포영": "Infinite Impermanence",
    "이펙트 뵐러": "Effect Veiler",
    "원시생명체 니비루": "Nibiru, the Primal Being",
    "죽은 자의 소생": "Monster Reborn",
    "금지된 일적": "Forbidden Droplet",
    "삼전의 재": "Triple Tactics Talent",
    "어리석은 매장": "Foolish Burial",
    "해피의 깃털": "Harpie's Feather Duster",
    "길항승부": "Evenly Matched",
    "명왕결계파": "Dark Ruler No More",
    "저택 와라시": "Ghost Belle & Haunted Mansion",
    "드롤 & 로크 버드": "Droll & Lock Bird",
    "유령토끼": "Ghost Ogre & Snow Rabbit",
    "아폴로우사": "Apollousa, Bow of the Goddess",
    "액세스코드 토커": "Accesscode Talker",
    "아이:피 마스카레나": "I:P Masquerena",
    "에스:피 리틀나이트": "S:P Little Knight",
    "티폰": "Super Starslayer TY-PHON",
    "제우스": "Divine Arsenal AA-ZEUS - Sky Thunder",
    "바로네스": "Baronne de Fleur",
    "디스 파테르": "Bystial Dis Pater",
}


def merge_glossary(custom_terms: dict[str, str] | None = None) -> dict[str, str]:
    """Merge the base 22-term Yu-Gi-Oh! slang glossary with optional user-supplied entries."""
    merged = dict(YUGIOH_SLANG_GLOSSARY)
    if custom_terms:
        for key, value in custom_terms.items():
            clean_key = str(key or "").strip()
            clean_val = str(value or "").strip()
            if clean_key and clean_val:
                merged[clean_key] = clean_val
    return merged


def format_glossary_for_prompt(custom_terms: dict[str, str] | None = None) -> str:
    """Format the Yu-Gi-Oh! slang-to-official-term glossary for the Rewrite prompt."""
    glossary = merge_glossary(custom_terms)
    return "\n".join(f"- `{slang}` → {official}" for slang, official in glossary.items())


def format_cross_lingual_hints() -> str:
    """Format Korean-to-English card name aliases so Rewrite can match English YGOPRODeck cards."""
    return "\n".join(f"- `{kr}` → `{en}`" for kr, en in KR_TO_EN_CARD_ALIASES.items())


def preview_glossary_expansion(
    text: str,
    custom_terms: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Return `(matched_term, expansion)` pairs found in `text` across slang and KR->EN aliases."""
    clean = (text or "").strip()
    if not clean:
        return []
    lower = clean.lower()
    matches: list[tuple[str, str]] = []
    seen: set[str] = set()

    for slang, official in merge_glossary(custom_terms).items():
        if slang.lower() in lower and slang not in seen:
            seen.add(slang)
            matches.append((slang, official))

    for kr_name, en_name in KR_TO_EN_CARD_ALIASES.items():
        if kr_name.lower() in lower and kr_name not in seen:
            seen.add(kr_name)
            matches.append((kr_name, en_name))

    return matches
