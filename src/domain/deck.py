from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

COMMON_CARD_PASSCODES: dict[int, str] = {
    14558127: "Ash Blossom & Joyous Spring",
    23434538: 'Maxx "C"',
    24224830: "Called by the Grave",
    65681983: "Crossout Designator",
    10045474: "Infinite Impermanence",
    97268402: "Effect Veiler",
    27204311: "Nibiru, the Primal Being",
    83764718: "Monster Reborn",
    24299458: "Forbidden Droplet",
    98127546: "Triple Tactics Talent",
    81439173: "Foolish Burial",
    18144506: "Harpie's Feather Duster",
    15693423: "Evenly Matched",
    54693926: "Dark Ruler No More",
    73642296: "Ghost Belle & Haunted Mansion",
    94145021: "Droll & Lock Bird",
    59438930: "Ghost Ogre & Snow Rabbit",
    4280258: "Apollousa, Bow of the Goddess",
    86066372: "Accesscode Talker",
    65741786: "I:P Masquerena",
    29301450: "S:P Little Knight",
    90448279: "Divine Arsenal AA-ZEUS - Sky Thunder",
    84815190: "Baronne de Fleur",
    19613556: "Heavy Storm",
    12580477: "Raigeki",
    53129443: "Dark Hole",
    40605147: "Solemn Strike",
    41420027: "Solemn Judgment",
    82732705: "Skill Drain",
    58921041: "Anti-Spell Fragrance",
    67750322: "Skull Meister",
    10817524: "D.D. Crow",
    35261759: "Pot of Desires",
    84211599: "Pot of Prosperity",
}

_HANDTRAP_HINTS = (
    "ash blossom",
    "maxx",
    "infinite impermanence",
    "effect veiler",
    "nibiru",
    "droll",
    "ghost belle",
    "ghost ogre",
    "d.d. crow",
    "우라라",
    "증식의 g",
    "무한포영",
    "뵐러",
    "니비루",
    "드롤",
    "와라시",
    "유령토끼",
    "크로우",
)

_CARE_STAPLE_HINTS = (
    "called by the grave",
    "crossout designator",
    "triple tactics",
    "forbidden droplet",
    "dark ruler",
    "evenly matched",
    "feather duster",
    "solemn",
    "무덤의 지명자",
    "말살의 지명자",
    "삼전의 재",
    "금지된 일적",
    "명왕결계파",
    "길항승부",
    "해피의 깃털",
)

_IMAGE_ID_RE = re.compile(r"/cards(?:_small)?/(\d+)\.(?:jpg|png|webp)")
_PREFIX_COUNT_RE = re.compile(r"^(\d+)\s*[xX×]?\s+(.+)$")
_SUFFIX_COUNT_RE = re.compile(r"^(.+?)\s*[xX×]\s*(\d+)$")
_TRAILING_COUNT_RE = re.compile(r"^(.+?)\s+(\d+)$")

SAMPLE_OCG_DECK_TEXT = """#main
3x 하루 우라라
2x 증식의 G
3x 무한포영
2x 이펙트 뵐러
2x 원시생명체 니비루
2x 무덤의 지명자
1x 말살의 지명자
2x 삼전의 재
2x 삼전의 호
2x 금지된 일적
2x 라이트닝 스톰
1x 죽은 자의 소생
1x 어리석은 매장
1x 증원
1x 해피의 깃털
1x 스네이크아이 엑셀
1x 티아라멘츠 셰이렌
1x 비스테드 마그나무트
1x 비스테드 드루이드브룸
3x 포풀루스 스네이크아이
3x 원죄보-스네이크아이
3x 화톳불

#extra
1x S:P 리틀나이트
2x I:P 마스카레나
2x 액세스코드 토커
2x 트로이메어 피닉스

!side
2x D.D. 크로우
2x 길항승부
2x 명왕결계파
"""

BANLIST_MAX_COPIES: dict[str, int] = {
    "forbidden": 0,
    "limited": 1,
    "semi-limited": 2,
    "unlimited": 3,
}


class DeckCardRow(BaseModel):
    """Normalized row describing one card entry in a parsed decklist."""

    section: Literal["main", "extra", "side"]
    query: str
    card_id: int = 0
    display_name: str
    name_en: str = ""
    card_type: str = "Unknown"
    category: Literal["Monster", "Spell", "Trap", "Extra", "Unknown"] = "Unknown"
    role: str = "기타/전개"
    count: int = 1
    ban_status: str = "Unlimited"
    max_allowed: int = 3
    violation: bool = False
    matched: bool = False
    image_url: str = ""


class DeckAnalysis(BaseModel):
    """Complete deck validation, composition, banlist legality, and hand-probability summary."""

    banlist_format: Literal["OCG", "TCG"] = "OCG"
    main_count: int = 0
    extra_count: int = 0
    side_count: int = 0
    monster_count: int = 0
    spell_count: int = 0
    trap_count: int = 0
    handtrap_count: int = 0
    care_staple_count: int = 0
    starter_estimate: int = 0
    unknown_passcodes: list[int] = Field(default_factory=list)
    unknown_names: list[str] = Field(default_factory=list)
    banlist_violations: list[str] = Field(default_factory=list)
    size_warnings: list[str] = Field(default_factory=list)
    cards: list[DeckCardRow] = Field(default_factory=list)
    opening_5: dict[str, float] = Field(default_factory=dict)
    opening_6: dict[str, float] = Field(default_factory=dict)


def extract_passcode_from_image_url(image_url: str) -> int:
    """Extract numeric Konami card passcode from a YGOPRODeck image URL."""
    match = _IMAGE_ID_RE.search(str(image_url or ""))
    return int(match.group(1)) if match else 0


def parse_ydk(content: str) -> dict[str, list[int]]:
    """Parse standard `.ydk` deck content into `main`, `extra`, and `side` passcode lists."""
    sections: dict[str, list[int]] = {"main": [], "extra": [], "side": []}
    current = "main"
    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower == "#main":
            current = "main"
            continue
        if lower == "#extra":
            current = "extra"
            continue
        if lower in ("!side", "#side"):
            current = "side"
            continue
        if line.startswith("#") or line.startswith("!"):
            continue
        if line.isdigit():
            sections[current].append(int(line))
    return sections


def parse_text_decklist(content: str) -> dict[str, list[tuple[str, int]]]:
    """Parse flexible Korean/English decklist lines (`3x 카드명`, `카드명 x2`, `카드명 2`, or `.ydk`)."""
    sections: dict[str, list[tuple[str, int]]] = {"main": [], "extra": [], "side": []}
    current = "main"
    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower in ("#main", "main", "메인", "메인 덱"):
            current = "main"
            continue
        if lower in ("#extra", "extra", "엑스트라", "엑스트라 덱"):
            current = "extra"
            continue
        if lower in ("!side", "#side", "side", "사이드", "사이드 덱"):
            current = "side"
            continue
        if line.startswith("#") or line.startswith("!"):
            continue
        if line.isdigit():
            sections[current].append((line, 1))
            continue

        count = 1
        name = line
        if m := _PREFIX_COUNT_RE.match(line):
            count = max(1, min(int(m.group(1)), 60))
            name = m.group(2).strip()
        elif m := _SUFFIX_COUNT_RE.match(line):
            name = m.group(1).strip()
            count = max(1, min(int(m.group(2)), 60))
        elif m := _TRAILING_COUNT_RE.match(line):
            name = m.group(1).strip()
            count = max(1, min(int(m.group(2)), 60))

        if name:
            sections[current].append((name, count))
    return sections


def hypergeometric_exact(deck_size: int, copies: int, hand_size: int, hits: int) -> float:
    """Exact hypergeometric probability P(X = hits)."""
    if deck_size <= 0 or hand_size <= 0 or copies < 0 or hits < 0:
        return 0.0
    if hits > copies or hits > hand_size or (hand_size - hits) > (deck_size - copies):
        return 0.0
    total_ways = math.comb(deck_size, hand_size)
    if total_ways == 0:
        return 0.0
    ways = math.comb(copies, hits) * math.comb(deck_size - copies, hand_size - hits)
    return ways / total_ways


def hypergeometric_at_least(
    deck_size: int,
    copies: int,
    hand_size: int,
    min_hits: int = 1,
) -> float:
    """Cumulative hypergeometric probability P(X >= min_hits)."""
    if deck_size <= 0 or hand_size <= 0 or min_hits <= 0:
        return 1.0 if min_hits <= 0 else 0.0
    copies = min(max(copies, 0), deck_size)
    hand_size = min(max(hand_size, 0), deck_size)
    max_hits = min(copies, hand_size)
    if min_hits > max_hits:
        return 0.0
    return sum(hypergeometric_exact(deck_size, copies, hand_size, k) for k in range(min_hits, max_hits + 1))


def compute_opening_hand_metrics(
    deck_size: int,
    starters: int,
    handtraps: int,
    bricks: int,
    hand_size: int = 5,
) -> dict[str, float]:
    """Compute key Yu-Gi-Oh! opening hand probabilities for a deck configuration."""
    effective_deck = max(deck_size, 1)
    starter_1plus = hypergeometric_at_least(effective_deck, starters, hand_size, min_hits=1)
    handtrap_1plus = hypergeometric_at_least(effective_deck, handtraps, hand_size, min_hits=1)
    handtrap_2plus = hypergeometric_at_least(effective_deck, handtraps, hand_size, min_hits=2)
    brick_0 = hypergeometric_exact(effective_deck, min(bricks, effective_deck), hand_size, 0)
    return {
        "starter_1plus": round(starter_1plus, 4),
        "handtrap_1plus": round(handtrap_1plus, 4),
        "handtrap_2plus": round(handtrap_2plus, 4),
        "brick_0": round(brick_0, 4),
        "ideal_hand_approx": round(starter_1plus * brick_0, 4),
    }


def _classify_card(card_type: str, name_blob: str, section: str) -> tuple[
    Literal["Monster", "Spell", "Trap", "Extra", "Unknown"],
    str,
]:
    ct = (card_type or "").lower()
    lower_name = name_blob.lower()

    is_extra = any(k in ct for k in ("fusion", "synchro", "xyz", "link")) or section == "extra"
    if is_extra:
        category: Literal["Monster", "Spell", "Trap", "Extra", "Unknown"] = "Extra"
    elif "spell" in ct:
        category = "Spell"
    elif "trap" in ct:
        category = "Trap"
    elif "monster" in ct:
        category = "Monster"
    else:
        category = "Unknown"

    if any(h in lower_name for h in _HANDTRAP_HINTS):
        return category, "패트랩"
    if any(h in lower_name for h in _CARE_STAPLE_HINTS):
        return category, "케어/범용"
    if category in ("Spell", "Trap") and any(
        k in lower_name for k in ("화톳불", "죄보", "원죄보", "어리석은 매장", "pot of", "욕망")
    ):
        return category, "초동/서치"
    if category == "Monster":
        return category, "전개/몬스터"
    if category == "Extra":
        return category, "엑스트라 에이스"
    return category, "마함/기타"


def _build_catalog_lookup(
    catalog_cards: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_id: dict[int, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for card in catalog_cards:
        cid = int(card.get("card_id") or 0) or extract_passcode_from_image_url(str(card.get("image_url") or ""))
        if cid > 0:
            by_id[cid] = card
        for field in ("name_kr", "name_en"):
            val = str(card.get(field) or "").strip().lower()
            if val and val not in by_name:
                by_name[val] = card
    return by_id, by_name


def analyze_deck(
    raw_input: str,
    catalog_cards: list[dict[str, Any]],
    banlist_format: Literal["OCG", "TCG"] = "OCG",
) -> DeckAnalysis:
    """Analyze a `.ydk` or text decklist against the catalog for legality, composition, and hand odds."""
    by_id, by_name = _build_catalog_lookup(catalog_cards)

    parsed_text = parse_text_decklist(raw_input)
    grouped: dict[tuple[str, str], int] = Counter()
    for sec in ("main", "extra", "side"):
        for query, count in parsed_text.get(sec, []):
            grouped[(sec, query)] += count

    rows: list[DeckCardRow] = []
    total_copies_by_identity: Counter[str] = Counter()
    unknown_passcodes: list[int] = []
    unknown_names: list[str] = []

    ban_field = "ban_ocg" if banlist_format == "OCG" else "ban_tcg"

    for (sec, query), count in grouped.items():
        matched_card: dict[str, Any] | None = None
        card_id = 0
        if query.isdigit():
            card_id = int(query)
            matched_card = by_id.get(card_id)
            if matched_card is None and card_id in COMMON_CARD_PASSCODES:
                en_alias = COMMON_CARD_PASSCODES[card_id].lower()
                matched_card = by_name.get(en_alias)
        else:
            matched_card = by_name.get(query.strip().lower())
            if matched_card is None:
                # Try partial normalized match when exact key misses
                q_low = query.strip().lower()
                for name_key, candidate in by_name.items():
                    if q_low == name_key or q_low in name_key:
                        matched_card = candidate
                        break

        if matched_card is not None:
            name_kr = str(matched_card.get("name_kr") or "").strip()
            name_en = str(matched_card.get("name_en") or "").strip()
            display_name = name_kr or name_en or query
            card_type = str(matched_card.get("card_type") or "")
            ban_status = str(matched_card.get(ban_field) or "Unlimited").strip() or "Unlimited"
            image_url = str(matched_card.get("image_url") or "")
            if not card_id:
                card_id = int(matched_card.get("card_id") or 0) or extract_passcode_from_image_url(image_url)
            identity_key = (name_en or display_name).lower()
            is_matched = True
        else:
            en_fallback = COMMON_CARD_PASSCODES.get(card_id, "") if card_id else ""
            display_name = en_fallback or query
            name_en = en_fallback
            card_type = "Unknown"
            ban_status = "Unlimited"
            image_url = f"https://images.ygoprodeck.com/images/cards/{card_id}.jpg" if card_id else ""
            identity_key = (en_fallback or query).lower()
            is_matched = bool(en_fallback)
            if not is_matched:
                if card_id:
                    unknown_passcodes.append(card_id)
                else:
                    unknown_names.append(query)

        max_allowed = BANLIST_MAX_COPIES.get(ban_status.lower(), 3)
        category, role = _classify_card(card_type, f"{display_name} {name_en}", sec)
        total_copies_by_identity[identity_key] += count

        rows.append(
            DeckCardRow(
                section=sec,  # type: ignore[arg-type]
                query=query,
                card_id=card_id,
                display_name=display_name,
                name_en=name_en,
                card_type=card_type,
                category=category,
                role=role,
                count=count,
                ban_status=ban_status,
                max_allowed=max_allowed,
                violation=False,
                matched=is_matched,
                image_url=image_url,
            )
        )

    violations: list[str] = []
    seen_violation_keys: set[str] = set()
    for row in rows:
        identity_key = (row.name_en or row.display_name).lower()
        combined = total_copies_by_identity[identity_key]
        if combined > row.max_allowed or row.count > row.max_allowed:
            row.violation = True
            if identity_key not in seen_violation_keys:
                seen_violation_keys.add(identity_key)
                violations.append(
                    f"{row.display_name} ({banlist_format} {row.ban_status}: 최대 {row.max_allowed}장, 현재 총 {combined}장)"
                )

    main_count = sum(r.count for r in rows if r.section == "main")
    extra_count = sum(r.count for r in rows if r.section == "extra")
    side_count = sum(r.count for r in rows if r.section == "side")

    monster_count = sum(r.count for r in rows if r.section == "main" and r.category == "Monster")
    spell_count = sum(r.count for r in rows if r.section == "main" and r.category == "Spell")
    trap_count = sum(r.count for r in rows if r.section == "main" and r.category == "Trap")
    handtrap_count = sum(r.count for r in rows if r.section == "main" and r.role == "패트랩")
    care_count = sum(r.count for r in rows if r.section == "main" and r.role == "케어/범용")
    starter_est = sum(
        r.count
        for r in rows
        if r.section == "main" and r.role in ("초동/서치", "전개/몬스터")
    )

    size_warnings: list[str] = []
    if main_count > 0 and main_count < 40:
        size_warnings.append(f"메인 덱이 {main_count}장입니다 (공식 규정 최소 40장).")
    elif main_count > 60:
        size_warnings.append(f"메인 덱이 {main_count}장입니다 (공식 규정 최대 60장).")
    if extra_count > 15:
        size_warnings.append(f"엑스트라 덱이 {extra_count}장입니다 (공식 규정 최대 15장).")
    if side_count > 15:
        size_warnings.append(f"사이드 덱이 {side_count}장입니다 (공식 규정 최대 15장).")

    deck_n = main_count if main_count >= 5 else 40
    opening_5 = compute_opening_hand_metrics(
        deck_size=deck_n,
        starters=starter_est,
        handtraps=handtrap_count,
        bricks=0,
        hand_size=5,
    )
    opening_6 = compute_opening_hand_metrics(
        deck_size=deck_n,
        starters=starter_est,
        handtraps=handtrap_count,
        bricks=0,
        hand_size=6,
    )

    return DeckAnalysis(
        banlist_format=banlist_format,
        main_count=main_count,
        extra_count=extra_count,
        side_count=side_count,
        monster_count=monster_count,
        spell_count=spell_count,
        trap_count=trap_count,
        handtrap_count=handtrap_count,
        care_staple_count=care_count,
        starter_estimate=starter_est,
        unknown_passcodes=sorted(set(unknown_passcodes)),
        unknown_names=sorted(set(unknown_names)),
        banlist_violations=violations,
        size_warnings=size_warnings,
        cards=rows,
        opening_5=opening_5,
        opening_6=opening_6,
    )


def build_deck_coach_prompt(analysis: DeckAnalysis) -> str:
    """Build a focused Yu-Gi-Oh! deck coaching prompt from a DeckAnalysis summary."""
    main_cards = [
        f"{r.display_name} x{r.count}" for r in analysis.cards if r.section == "main"
    ]
    extra_cards = [
        f"{r.display_name} x{r.count}" for r in analysis.cards if r.section == "extra"
    ]
    violation_note = (
        "; ".join(analysis.banlist_violations)
        if analysis.banlist_violations
        else "금제 위반 없음"
    )
    starter_pct = round(analysis.opening_5.get("starter_1plus", 0.0) * 100, 1)
    ht_pct = round(analysis.opening_5.get("handtrap_1plus", 0.0) * 100, 1)

    return (
        f"내 {analysis.banlist_format} 덱 구성을 진단해줘.\n"
        f"- 덱 규모: 메인 {analysis.main_count}장 / 엑스트라 {analysis.extra_count}장 / 사이드 {analysis.side_count}장\n"
        f"- 구성 비율: 몬스터 {analysis.monster_count} · 마법 {analysis.spell_count} · 함정 {analysis.trap_count} "
        f"(패트랩 {analysis.handtrap_count}장, 케어/범용 {analysis.care_staple_count}장)\n"
        f"- 선공 5장 확률 추정: 초동/전개 카드 1장+ {starter_pct}%, 패트랩 1장+ {ht_pct}%\n"
        f"- {analysis.banlist_format} 금제 체크: {violation_note}\n"
        f"- 메인 주요 카드: {', '.join(main_cards[:20])}\n"
        f"- 엑스트라 주요 카드: {', '.join(extra_cards[:10])}\n"
        "패트랩 케어 안정성, 금제 대응 대체 카드, 그리고 현 메타 대비 개선 포인트를 추천해줘."
    )
