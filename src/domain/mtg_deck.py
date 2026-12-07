from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.domain.deck import hypergeometric_at_least, hypergeometric_exact

MTGFormat = Literal["Standard", "Modern", "Commander"]

BASIC_LAND_NAMES: set[str] = {
    "plains",
    "island",
    "swamp",
    "mountain",
    "forest",
    "wastes",
    "snow-covered plains",
    "snow-covered island",
    "snow-covered swamp",
    "snow-covered mountain",
    "snow-covered forest",
    "평원",
    "섬",
    "늪",
    "산",
    "숲",
    "황무지",
}

_SET_SUFFIX_RE = re.compile(r"\s*\([A-Za-z0-9]{2,6}\)\s*\d*\s*$")
_PREFIX_COUNT_RE = re.compile(r"^(\d+)\s*[xX×]?\s+(.+)$")
_SUFFIX_COUNT_RE = re.compile(r"^(.+?)\s*[xX×]\s*(\d+)$")

_INTERACTION_HINTS = (
    "lightning bolt",
    "counterspell",
    "force of will",
    "fatal push",
    "swords to plowshares",
    "path to exile",
    "thoughtseize",
    "wrath of god",
    "cyclonic rift",
    "번개",
    "주문 무효화",
    "강제 의지",
    "절명의 칼날",
    "쟁기를 보습으로",
    "강압",
    "신의 분노",
    "사이클론 균열",
)

SAMPLE_MTG_DECKS: dict[str, str] = {
    "Modern": """Deck
4 Lightning Bolt
4 Counterspell
2 Fatal Push
4 Thoughtseize
4 Orcish Bowmasters
4 Sheoldred, the Apocalypse
4 Llanowar Elves
4 Cyclonic Rift
4 Wrath of God
2 Atraxa, Grand Unifier
12 Island
8 Swamp
4 Mountain

Sideboard
2 Fatal Push
2 Atraxa, Grand Unifier
""",
    "Commander": """Commander
1 Atraxa, Grand Unifier

Deck
1 Sol Ring
1 Swords to Plowshares
1 Counterspell
1 Force of Will
1 Cultivate
1 Rhystic Study
1 Demonic Tutor
1 Reanimate
1 Entomb
1 Cyclonic Rift
1 Wrath of God
1 Llanowar Elves
1 Brainstorm
1 Fatal Push
1 Thoughtseize
1 Sheoldred, the Apocalypse
1 Orcish Bowmasters
1 The One Ring
21 Island
20 Forest
20 Plains
20 Swamp
""",
    "Standard": """Deck
4 Llanowar Elves
4 Sheoldred, the Apocalypse
4 Atraxa, Grand Unifier
24 Forest
24 Swamp
""",
}


class MTGDeckCardRow(BaseModel):
    """Normalized row describing one card entry in a parsed MTG decklist."""

    section: Literal["main", "commander", "sideboard"]
    query: str
    display_name: str
    name_en: str = ""
    mana_cost: str = ""
    cmc: float = 0.0
    colors: list[str] = Field(default_factory=list)
    color_identity: list[str] = Field(default_factory=list)
    card_type: str = "Unknown"
    category: Literal["Land", "Creature", "Instant/Sorcery", "Other", "Unknown"] = "Unknown"
    count: int = 1
    legality: str = "unknown"
    violation: bool = False
    violation_reason: str = ""
    matched: bool = False
    image_url: str = ""


class MTGDeckAnalysis(BaseModel):
    """Complete MTG deck validation, mana curve, color balance, legality, and 7-card hand odds."""

    deck_format: MTGFormat = "Modern"
    main_count: int = 0
    commander_count: int = 0
    sideboard_count: int = 0
    land_count: int = 0
    creature_count: int = 0
    instant_sorcery_count: int = 0
    other_nonland_count: int = 0
    avg_cmc: float = 0.0
    mana_curve: dict[str, int] = Field(default_factory=dict)
    color_counts: dict[str, int] = Field(default_factory=dict)
    legality_violations: list[str] = Field(default_factory=list)
    size_warnings: list[str] = Field(default_factory=list)
    unknown_names: list[str] = Field(default_factory=list)
    cards: list[MTGDeckCardRow] = Field(default_factory=list)
    opening_7: dict[str, float] = Field(default_factory=dict)
    opening_8: dict[str, float] = Field(default_factory=dict)


def parse_mtg_decklist(content: str) -> dict[str, list[tuple[str, int]]]:
    """Parse MTG Arena / Moxfield / Korean text decklists into `main`, `commander`, and `sideboard`."""
    sections: dict[str, list[tuple[str, int]]] = {"main": [], "commander": [], "sideboard": []}
    current = "main"

    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower in ("deck", "main", "mainboard", "메인", "메인 덱"):
            current = "main"
            continue
        if lower in ("commander", "커맨더", "통솔자"):
            current = "commander"
            continue
        if lower in ("sideboard", "side", "!side", "사이드", "사이드보드"):
            current = "sideboard"
            continue
        if line.startswith("//") or line.startswith("#") or line.startswith("!"):
            continue

        count = 1
        name = line
        if m := _PREFIX_COUNT_RE.match(line):
            count = max(1, min(int(m.group(1)), 100))
            name = m.group(2).strip()
        elif m := _SUFFIX_COUNT_RE.match(line):
            name = m.group(1).strip()
            count = max(1, min(int(m.group(2)), 100))

        name = _SET_SUFFIX_RE.sub("", name).strip()
        if name:
            sections[current].append((name, count))

    return sections


def compute_mtg_opening_hand_metrics(
    deck_size: int,
    lands: int,
    early_plays: int,
    interaction: int,
    hand_size: int = 7,
) -> dict[str, float]:
    """Compute key MTG opening hand hypergeometric probabilities (lands, early plays, interaction)."""
    eff_deck = max(deck_size, 1)
    clamped_lands = min(max(lands, 0), eff_deck)
    lands_2_to_4 = sum(
        hypergeometric_exact(eff_deck, clamped_lands, hand_size, k) for k in (2, 3, 4)
    )
    land_screw_0_1 = sum(
        hypergeometric_exact(eff_deck, clamped_lands, hand_size, k) for k in (0, 1)
    )
    land_flood_5plus = hypergeometric_at_least(eff_deck, clamped_lands, hand_size, min_hits=5)
    early_play_1plus = hypergeometric_at_least(eff_deck, early_plays, hand_size, min_hits=1)
    interaction_1plus = hypergeometric_at_least(eff_deck, interaction, hand_size, min_hits=1)
    return {
        "lands_2_to_4": round(lands_2_to_4, 4),
        "land_screw_0_1": round(land_screw_0_1, 4),
        "land_flood_5plus": round(land_flood_5plus, 4),
        "early_play_1plus": round(early_play_1plus, 4),
        "interaction_1plus": round(interaction_1plus, 4),
    }


def _classify_mtg_category(
    card_type: str,
    name_blob: str,
) -> Literal["Land", "Creature", "Instant/Sorcery", "Other", "Unknown"]:
    ct = (card_type or "").lower()
    lower_name = name_blob.lower()
    if "land" in ct or lower_name in BASIC_LAND_NAMES:
        return "Land"
    if "creature" in ct:
        return "Creature"
    if "instant" in ct or "sorcery" in ct:
        return "Instant/Sorcery"
    if ct:
        return "Other"
    return "Unknown"


def _infer_basic_land_color(name_lower: str) -> list[str]:
    mapping = {
        "plains": ["W"],
        "평원": ["W"],
        "island": ["U"],
        "섬": ["U"],
        "swamp": ["B"],
        "늪": ["B"],
        "mountain": ["R"],
        "산": ["R"],
        "forest": ["G"],
        "숲": ["G"],
        "wastes": [],
        "황무지": [],
    }
    for key, col in mapping.items():
        if key in name_lower:
            return col
    return []


def _build_mtg_lookup(catalog_cards: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for card in catalog_cards:
        for field in ("name_kr", "name_en"):
            val = str(card.get(field) or "").strip().lower()
            if val and val not in by_name:
                by_name[val] = card
    return by_name


def analyze_mtg_deck(
    raw_input: str,
    catalog_cards: list[dict[str, Any]],
    deck_format: MTGFormat = "Modern",
) -> MTGDeckAnalysis:
    """Analyze an MTG decklist for format legality, copy limits, mana curve, color spread, and hand odds."""
    by_name = _build_mtg_lookup(catalog_cards)
    parsed = parse_mtg_decklist(raw_input)

    grouped: dict[tuple[str, str], int] = Counter()
    for sec in ("commander", "main", "sideboard"):
        for query, count in parsed.get(sec, []):
            grouped[(sec, query)] += count

    legality_field = {
        "Standard": "legal_standard",
        "Modern": "legal_modern",
        "Commander": "legal_commander",
    }[deck_format]

    rows: list[MTGDeckCardRow] = []
    total_copies_by_identity: Counter[str] = Counter()
    unknown_names: list[str] = []

    for (sec, query), count in grouped.items():
        q_low = query.strip().lower()
        matched_card = by_name.get(q_low)
        if matched_card is None:
            for name_key, candidate in by_name.items():
                if q_low == name_key or q_low in name_key:
                    matched_card = candidate
                    break

        is_basic = q_low in BASIC_LAND_NAMES
        if matched_card is not None:
            name_kr = str(matched_card.get("name_kr") or "").strip()
            name_en = str(matched_card.get("name_en") or "").strip()
            display_name = name_kr or name_en or query
            mana_cost = str(matched_card.get("mana_cost") or "").strip()
            cmc = float(matched_card.get("cmc") or 0.0)
            colors = list(matched_card.get("colors") or [])
            color_identity = list(matched_card.get("color_identity") or colors)
            card_type = str(matched_card.get("card_type") or "")
            legality = str(matched_card.get(legality_field) or "not_legal").strip()
            image_url = str(matched_card.get("image_url") or "")
            is_matched = True
        elif is_basic:
            display_name = query
            name_en = query
            mana_cost = ""
            cmc = 0.0
            colors = []
            color_identity = _infer_basic_land_color(q_low)
            card_type = "Basic Land"
            legality = "legal"
            image_url = ""
            is_matched = True
        else:
            display_name = query
            name_en = ""
            mana_cost = ""
            cmc = 0.0
            colors = []
            color_identity = []
            card_type = "Unknown"
            legality = "unknown"
            image_url = ""
            is_matched = False
            unknown_names.append(query)

        category = _classify_mtg_category(card_type, f"{display_name} {name_en}")
        identity_key = (name_en or display_name).lower()
        total_copies_by_identity[identity_key] += count

        rows.append(
            MTGDeckCardRow(
                section=sec,  # type: ignore[arg-type]
                query=query,
                display_name=display_name,
                name_en=name_en,
                mana_cost=mana_cost,
                cmc=cmc,
                colors=colors,
                color_identity=color_identity,
                card_type=card_type,
                category=category,
                count=count,
                legality=legality,
                matched=is_matched,
                image_url=image_url,
            )
        )

    commander_identity: set[str] = set()
    has_commander = False
    for r in rows:
        if r.section == "commander":
            has_commander = True
            commander_identity.update(r.color_identity)

    max_copy_limit = 1 if deck_format == "Commander" else 4
    violations: list[str] = []
    seen_violation_keys: set[str] = set()

    for row in rows:
        identity_key = (row.name_en or row.display_name).lower()
        is_basic = identity_key in BASIC_LAND_NAMES or "basic land" in row.card_type.lower()
        combined = total_copies_by_identity[identity_key]
        reasons: list[str] = []

        if not is_basic and combined > max_copy_limit:
            reasons.append(f"{deck_format} 최대 {max_copy_limit}장 제한 초과 (현재 {combined}장)")
        if row.matched and row.legality in ("banned", "not_legal"):
            reasons.append(f"{deck_format} 포맷 사용 불가 ({row.legality})")
        if deck_format == "Commander" and has_commander and row.section != "commander":
            outside_colors = set(row.color_identity) - commander_identity
            if outside_colors:
                reasons.append(f"커맨더 색 정체성 위반 ({', '.join(sorted(outside_colors))})")

        if reasons:
            row.violation = True
            row.violation_reason = "; ".join(reasons)
            if identity_key not in seen_violation_keys:
                seen_violation_keys.add(identity_key)
                violations.append(f"{row.display_name}: {row.violation_reason}")

    main_count = sum(r.count for r in rows if r.section == "main")
    commander_count = sum(r.count for r in rows if r.section == "commander")
    sideboard_count = sum(r.count for r in rows if r.section == "sideboard")

    play_rows = [r for r in rows if r.section in ("main", "commander")]
    land_count = sum(r.count for r in play_rows if r.category == "Land")
    creature_count = sum(r.count for r in play_rows if r.category == "Creature")
    inst_sorc_count = sum(r.count for r in play_rows if r.category == "Instant/Sorcery")
    other_count = sum(r.count for r in play_rows if r.category in ("Other", "Unknown"))

    curve_buckets = {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6+": 0}
    color_counts = {"W": 0, "U": 0, "B": 0, "R": 0, "G": 0, "C": 0}
    nonland_total_cmc = 0.0
    nonland_count = 0
    early_play_count = 0
    interaction_count = 0

    for r in play_rows:
        if r.category != "Land":
            nonland_count += r.count
            nonland_total_cmc += r.cmc * r.count
            cmc_int = int(round(r.cmc))
            bucket = "6+" if cmc_int >= 6 else str(max(0, cmc_int))
            curve_buckets[bucket] += r.count
            if r.cmc <= 2.0:
                early_play_count += r.count

        name_blob = f"{r.display_name} {r.name_en}".lower()
        if any(h in name_blob for h in _INTERACTION_HINTS):
            interaction_count += r.count

        if not r.colors:
            if r.category != "Land":
                color_counts["C"] += r.count
        else:
            for col in r.colors:
                if col in color_counts:
                    color_counts[col] += r.count

    avg_cmc = round(nonland_total_cmc / nonland_count, 2) if nonland_count > 0 else 0.0

    size_warnings: list[str] = []
    if deck_format == "Commander":
        total_cmd_deck = main_count + commander_count
        if total_cmd_deck > 0 and total_cmd_deck != 100:
            size_warnings.append(f"커맨더 덱은 커맨더 포함 정확히 100장이어야 합니다 (현재 {total_cmd_deck}장).")
        if sideboard_count > 0:
            size_warnings.append("커맨더 포맷은 공식적으로 사이드보드를 사용하지 않습니다.")
    else:
        if main_count > 0 and main_count < 60:
            size_warnings.append(f"{deck_format} 메인 덱은 최소 60장입니다 (현재 {main_count}장).")
        if sideboard_count > 15:
            size_warnings.append(f"사이드보드는 최대 15장입니다 (현재 {sideboard_count}장).")

    deck_n = (main_count + commander_count) if (main_count + commander_count) >= 7 else (100 if deck_format == "Commander" else 60)
    opening_7 = compute_mtg_opening_hand_metrics(
        deck_size=deck_n,
        lands=land_count,
        early_plays=early_play_count,
        interaction=interaction_count,
        hand_size=7,
    )
    opening_8 = compute_mtg_opening_hand_metrics(
        deck_size=deck_n,
        lands=land_count,
        early_plays=early_play_count,
        interaction=interaction_count,
        hand_size=8,
    )

    return MTGDeckAnalysis(
        deck_format=deck_format,
        main_count=main_count,
        commander_count=commander_count,
        sideboard_count=sideboard_count,
        land_count=land_count,
        creature_count=creature_count,
        instant_sorcery_count=inst_sorc_count,
        other_nonland_count=other_count,
        avg_cmc=avg_cmc,
        mana_curve=curve_buckets,
        color_counts=color_counts,
        legality_violations=violations,
        size_warnings=size_warnings,
        unknown_names=sorted(set(unknown_names)),
        cards=rows,
        opening_7=opening_7,
        opening_8=opening_8,
    )


def build_mtg_deck_coach_prompt(analysis: MTGDeckAnalysis) -> str:
    """Build a focused MTG deck coaching prompt from an MTGDeckAnalysis summary."""
    play_cards = [
        f"{r.display_name} x{r.count}" for r in analysis.cards if r.section in ("main", "commander")
    ]
    violation_note = (
        "; ".join(analysis.legality_violations)
        if analysis.legality_violations
        else "포맷 적법성 위반 없음"
    )
    keep_pct = round(analysis.opening_7.get("lands_2_to_4", 0.0) * 100, 1)
    screw_pct = round(analysis.opening_7.get("land_screw_0_1", 0.0) * 100, 1)

    return (
        f"내 MTG {analysis.deck_format} 덱 구성을 진단해줘.\n"
        f"- 덱 규모: 메인 {analysis.main_count}장 / 커맨더 {analysis.commander_count}장 / 사이드보드 {analysis.sideboard_count}장\n"
        f"- 구성 비율: 대지 {analysis.land_count} · 생물 {analysis.creature_count} · "
        f"순간/집중마법 {analysis.instant_sorcery_count} · 기타 {analysis.other_nonland_count} (평균 CMC {analysis.avg_cmc})\n"
        f"- 선공 7장 핸드 확률: 대지 2~4장(안정 핸드) {keep_pct}%, 마나 스크류(0~1장) {screw_pct}%\n"
        f"- {analysis.deck_format} 적법성 체크: {violation_note}\n"
        f"- 주요 카드 목록: {', '.join(play_cards[:22])}\n"
        "마나 커브와 대지 비율, 상호작용(카운터/디나이얼) 안정성, 그리고 현재 메타 대비 업그레이드 카드를 추천해줘."
    )
