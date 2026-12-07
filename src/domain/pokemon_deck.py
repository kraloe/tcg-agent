from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.domain.deck import hypergeometric_at_least, hypergeometric_exact

PokemonFormat = Literal["Standard", "Expanded"]

BASIC_ENERGY_HINTS: tuple[str, ...] = (
    "basic fire energy",
    "basic water energy",
    "basic grass energy",
    "basic lightning energy",
    "basic psychic energy",
    "basic fighting energy",
    "basic darkness energy",
    "basic metal energy",
    "basic fairy energy",
    "fire energy",
    "water energy",
    "grass energy",
    "lightning energy",
    "psychic energy",
    "fighting energy",
    "darkness energy",
    "metal energy",
    "기본 불꽃 에너지",
    "기본 물 에너지",
    "기본 풀 에너지",
    "기본 번개 에너지",
    "기본 초 에너지",
    "기본 격투 에너지",
    "기본 악 에너지",
    "기본 강철 에너지",
)

_BALL_SEARCH_HINTS = (
    "nest ball",
    "ultra ball",
    "buddy-buddy poffin",
    "네스트볼",
    "하이퍼볼",
    "단짝 포핀",
)

_PTCGL_SET_SUFFIX_RE = re.compile(r"\s+[A-Z0-9-]{2,6}\s+\d+[a-zA-Z]?$")
_PREFIX_COUNT_RE = re.compile(r"^(\d+)\s*[xX×]?\s+(.+)$")
_SUFFIX_COUNT_RE = re.compile(r"^(.+?)\s*[xX×]\s*(\d+)$")
_SECTION_HEADER_RE = re.compile(r"^(pok[eé]mon|trainer|energy|포켓몬|트레이너스|에너지)\s*:?\s*\d*$", re.IGNORECASE)

SAMPLE_POKEMON_DECKS: dict[str, str] = {
    "Standard": """Pokémon: 19
4 Charmander OBF 26
1 Charmeleon OBF 27
3 Charizard ex OBF 125
2 Pidgey OBF 162
2 Pidgeot ex OBF 164
1 Fezandipiti ex SFA 38
2 Dragapult ex TWM 130
2 Dusknoir SFA 20
2 Teal Mask Ogerpon ex TWM 25

Trainer: 31
4 Nest Ball SVI 181
4 Ultra Ball SVI 196
4 Rare Candy SVI 191
4 Arven SVI 166
4 Iono PAL 185
3 Boss's Orders PAL 172
3 Night Stretcher SFA 61
4 Counter Catcher PAR 160
1 Prime Catcher TEF 157

Energy: 10
10 Basic Fire Energy SVE 2
""",
    "Expanded": """Pokémon: 18
4 Charmander
2 Charmeleon
3 Charizard ex
3 Pidgey
2 Pidgeot ex
2 Gardevoir ex
2 Fezandipiti ex

Trainer: 30
4 Nest Ball
4 Ultra Ball
4 Rare Candy
4 Arven
4 Iono
3 Boss's Orders
3 Night Stretcher
3 Counter Catcher
1 Prime Catcher

Energy: 12
12 Basic Fire Energy
""",
}


class PokemonDeckCardRow(BaseModel):
    """Normalized row describing one card entry in a parsed Pokémon TCG decklist."""

    query: str
    display_name: str
    name_en: str = ""
    supertype: Literal["Pokémon", "Trainer", "Energy", "Unknown"] = "Unknown"
    subtypes: list[str] = Field(default_factory=list)
    hp: int = 0
    regulation_mark: str = ""
    count: int = 1
    legality: str = "unknown"
    is_ace_spec: bool = False
    is_basic_pokemon: bool = False
    is_basic_energy: bool = False
    violation: bool = False
    violation_reason: str = ""
    matched: bool = False
    image_url: str = ""


class PokemonDeckAnalysis(BaseModel):
    """Complete Pokémon TCG 60-card legality, ACE SPEC, regulation, mulligan & prize risk analysis."""

    deck_format: PokemonFormat = "Standard"
    total_count: int = 0
    pokemon_count: int = 0
    basic_pokemon_count: int = 0
    trainer_count: int = 0
    supporter_count: int = 0
    item_count: int = 0
    energy_count: int = 0
    ace_spec_count: int = 0
    regulation_counts: dict[str, int] = Field(default_factory=dict)
    legality_violations: list[str] = Field(default_factory=list)
    size_warnings: list[str] = Field(default_factory=list)
    unknown_names: list[str] = Field(default_factory=list)
    cards: list[PokemonDeckCardRow] = Field(default_factory=list)
    opening_7: dict[str, float] = Field(default_factory=dict)
    prize_risks: dict[str, float] = Field(default_factory=dict)


def parse_pokemon_decklist(content: str) -> list[tuple[str, int]]:
    """Parse PTCGL / Limitless / Korean text Pokémon decklists into `(card_name, count)` pairs."""
    items: list[tuple[str, int]] = []
    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#") or line.startswith("//") or line.startswith("!"):
            continue
        if _SECTION_HEADER_RE.match(line) or line.lower().startswith("total cards"):
            continue

        count = 1
        name = line
        if m := _PREFIX_COUNT_RE.match(line):
            count = max(1, min(int(m.group(1)), 60))
            name = m.group(2).strip()
        elif m := _SUFFIX_COUNT_RE.match(line):
            name = m.group(1).strip()
            count = max(1, min(int(m.group(2)), 60))

        name = _PTCGL_SET_SUFFIX_RE.sub("", name).strip()
        name = name.replace("{R}", "Fire").replace("{W}", "Water").replace("{G}", "Grass")
        name = name.replace("{L}", "Lightning").replace("{P}", "Psychic").replace("{F}", "Fighting")
        name = name.replace("{D}", "Darkness").replace("{M}", "Metal")
        name = re.sub(r"\s{2,}", " ", name).strip()
        if name:
            items.append((name, count))
    return items


def compute_pokemon_hand_and_prize_metrics(
    deck_size: int,
    basics: int,
    supporters: int,
    balls: int,
    energies: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute 7-card opening hand odds (including mulligan rate) and 6-card prize trap risks."""
    eff_deck = max(deck_size, 7)
    mulligan_rate = hypergeometric_exact(eff_deck, min(max(basics, 0), eff_deck), 7, 0)
    basic_1plus = 1.0 - mulligan_rate
    supporter_1plus = hypergeometric_at_least(eff_deck, supporters, 7, min_hits=1)
    ball_1plus = hypergeometric_at_least(eff_deck, balls, 7, min_hits=1)
    energy_1plus = hypergeometric_at_least(eff_deck, energies, 7, min_hits=1)

    opening_7 = {
        "mulligan_rate": round(mulligan_rate, 4),
        "basic_1plus": round(basic_1plus, 4),
        "supporter_1plus": round(supporter_1plus, 4),
        "ball_search_1plus": round(ball_1plus, 4),
        "energy_1plus": round(energy_1plus, 4),
    }

    prize_risks = {
        "copy_1_prized": round(hypergeometric_at_least(eff_deck, 1, 6, min_hits=1), 4),
        "copy_2_any_prized": round(hypergeometric_at_least(eff_deck, 2, 6, min_hits=1), 4),
        "copy_2_both_prized": round(hypergeometric_exact(eff_deck, 2, 6, 2), 4),
        "copy_4_any_prized": round(hypergeometric_at_least(eff_deck, 4, 6, min_hits=1), 4),
    }
    return opening_7, prize_risks


def _is_basic_energy_name(name_lower: str) -> bool:
    return any(hint in name_lower for hint in BASIC_ENERGY_HINTS)


def _build_pokemon_lookup(catalog_cards: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for card in catalog_cards:
        for field in ("name_kr", "name_en"):
            val = str(card.get(field) or "").strip().lower()
            if val and val not in by_name:
                by_name[val] = card
    return by_name


def analyze_pokemon_deck(
    raw_input: str,
    catalog_cards: list[dict[str, Any]],
    deck_format: PokemonFormat = "Standard",
) -> PokemonDeckAnalysis:
    """Analyze a Pokémon TCG decklist for 60-card legality, ACE SPEC limit, regulation, and prize odds."""
    by_name = _build_pokemon_lookup(catalog_cards)
    parsed = parse_pokemon_decklist(raw_input)

    grouped: dict[str, int] = Counter()
    for query, count in parsed:
        grouped[query] += count

    legality_field = "legal_standard" if deck_format == "Standard" else "legal_expanded"

    rows: list[PokemonDeckCardRow] = []
    total_copies_by_identity: Counter[str] = Counter()
    unknown_names: list[str] = []

    for query, count in grouped.items():
        q_low = query.strip().lower()
        matched_card = by_name.get(q_low)
        if matched_card is None:
            for name_key, candidate in by_name.items():
                if q_low == name_key or q_low in name_key:
                    matched_card = candidate
                    break

        is_basic_energy = _is_basic_energy_name(q_low)
        if matched_card is not None:
            name_kr = str(matched_card.get("name_kr") or "").strip()
            name_en = str(matched_card.get("name_en") or "").strip()
            display_name = name_kr or name_en or query
            raw_super = str(matched_card.get("supertype") or "Pokémon").strip()
            supertype: Literal["Pokémon", "Trainer", "Energy", "Unknown"] = (
                raw_super if raw_super in ("Pokémon", "Trainer", "Energy") else "Unknown"  # type: ignore[assignment]
            )
            subtypes = [str(s) for s in (matched_card.get("subtypes") or [])]
            hp = int(matched_card.get("hp") or 0)
            reg = str(matched_card.get("regulation_mark") or "").strip()
            legality = str(matched_card.get(legality_field) or "not_legal").strip()
            image_url = str(matched_card.get("image_url") or "")
            is_matched = True
            is_basic_energy = is_basic_energy or (
                supertype == "Energy" and any(s.lower() == "basic" for s in subtypes)
            )
        elif is_basic_energy:
            display_name = query
            name_en = query
            supertype = "Energy"
            subtypes = ["Basic"]
            hp = 0
            reg = ""
            legality = "legal"
            image_url = ""
            is_matched = True
        else:
            display_name = query
            name_en = ""
            supertype = "Unknown"
            subtypes = []
            hp = 0
            reg = ""
            legality = "unknown"
            image_url = ""
            is_matched = False
            unknown_names.append(query)

        subtypes_lower = {s.lower() for s in subtypes}
        is_ace_spec = "ace spec" in subtypes_lower or "ace spec" in query.lower()
        is_basic_pokemon = supertype == "Pokémon" and "basic" in subtypes_lower

        identity_key = (name_en or display_name).lower()
        total_copies_by_identity[identity_key] += count

        rows.append(
            PokemonDeckCardRow(
                query=query,
                display_name=display_name,
                name_en=name_en,
                supertype=supertype,
                subtypes=subtypes,
                hp=hp,
                regulation_mark=reg,
                count=count,
                legality=legality,
                is_ace_spec=is_ace_spec,
                is_basic_pokemon=is_basic_pokemon,
                is_basic_energy=is_basic_energy,
                matched=is_matched,
                image_url=image_url,
            )
        )

    ace_spec_total = sum(r.count for r in rows if r.is_ace_spec)
    violations: list[str] = []
    seen_violation_keys: set[str] = set()

    for row in rows:
        identity_key = (row.name_en or row.display_name).lower()
        combined = total_copies_by_identity[identity_key]
        reasons: list[str] = []

        if not row.is_basic_energy and combined > 4:
            reasons.append(f"동일 카드명 최대 4장 제한 초과 (현재 {combined}장)")
        if row.is_ace_spec and combined > 1:
            reasons.append(f"ACE SPEC 카드는 최대 1장만 투입 가능 (현재 {combined}장)")
        if row.matched and row.legality != "legal":
            reasons.append(f"{deck_format} 포맷 사용 불가 ({row.legality})")

        if reasons:
            row.violation = True
            row.violation_reason = "; ".join(reasons)
            if identity_key not in seen_violation_keys:
                seen_violation_keys.add(identity_key)
                violations.append(f"{row.display_name}: {row.violation_reason}")

    if ace_spec_total > 1:
        violations.append(
            f"ACE SPEC 전체 합계 초과: 종류 무관 덱 통틀어 최대 1장까지 허용됩니다 (현재 총 {ace_spec_total}장)."
        )

    total_count = sum(r.count for r in rows)
    pokemon_count = sum(r.count for r in rows if r.supertype == "Pokémon")
    basic_pokemon_count = sum(r.count for r in rows if r.is_basic_pokemon)
    trainer_count = sum(r.count for r in rows if r.supertype == "Trainer")
    supporter_count = sum(
        r.count for r in rows if r.supertype == "Trainer" and any(s.lower() == "supporter" for s in r.subtypes)
    )
    item_count = sum(
        r.count for r in rows if r.supertype == "Trainer" and any(s.lower() == "item" for s in r.subtypes)
    )
    energy_count = sum(r.count for r in rows if r.supertype == "Energy")

    ball_count = sum(
        r.count
        for r in rows
        if any(h in f"{r.display_name} {r.name_en}".lower() for h in _BALL_SEARCH_HINTS)
    )

    reg_counts: dict[str, int] = {"G": 0, "H": 0, "I": 0, "기본 에너지/기타": 0}
    for r in rows:
        reg = r.regulation_mark.upper()
        if reg in ("G", "H", "I"):
            reg_counts[reg] += r.count
        else:
            reg_counts["기본 에너지/기타"] += r.count

    size_warnings: list[str] = []
    if total_count > 0 and total_count != 60:
        size_warnings.append(f"포켓몬 TCG 공식 덱은 정확히 60장이어야 합니다 (현재 {total_count}장).")
    if total_count > 0 and basic_pokemon_count == 0:
        size_warnings.append("덱에 기본(Basic) 포켓몬이 최소 1장 이상 포함되어야 게임을 시작할 수 있습니다.")

    opening_7, prize_risks = compute_pokemon_hand_and_prize_metrics(
        deck_size=total_count if total_count >= 7 else 60,
        basics=basic_pokemon_count,
        supporters=supporter_count,
        balls=ball_count,
        energies=energy_count,
    )

    return PokemonDeckAnalysis(
        deck_format=deck_format,
        total_count=total_count,
        pokemon_count=pokemon_count,
        basic_pokemon_count=basic_pokemon_count,
        trainer_count=trainer_count,
        supporter_count=supporter_count,
        item_count=item_count,
        energy_count=energy_count,
        ace_spec_count=ace_spec_total,
        regulation_counts=reg_counts,
        legality_violations=violations,
        size_warnings=size_warnings,
        unknown_names=sorted(set(unknown_names)),
        cards=rows,
        opening_7=opening_7,
        prize_risks=prize_risks,
    )


def build_pokemon_deck_coach_prompt(analysis: PokemonDeckAnalysis) -> str:
    """Build a focused Pokémon TCG deck coaching prompt from a PokemonDeckAnalysis summary."""
    card_list = [f"{r.display_name} x{r.count}" for r in analysis.cards]
    violation_note = (
        "; ".join(analysis.legality_violations)
        if analysis.legality_violations
        else "규정 위반 없음"
    )
    mulligan_pct = round(analysis.opening_7.get("mulligan_rate", 0.0) * 100, 1)
    basic_pct = round(analysis.opening_7.get("basic_1plus", 0.0) * 100, 1)

    return (
        f"내 포켓몬 TCG {analysis.deck_format} 60장 덱 구성을 진단해줘.\n"
        f"- 덱 규모: 총 {analysis.total_count}장 (포켓몬 {analysis.pokemon_count} · 기본 {analysis.basic_pokemon_count} · "
        f"트레이너스 {analysis.trainer_count} [서포트 {analysis.supporter_count}] · 에너지 {analysis.energy_count})\n"
        f"- ACE SPEC 투입: {analysis.ace_spec_count}장 | 레귤레이션 분포: {analysis.regulation_counts}\n"
        f"- 첫 패 7장 확률: 기본 포켓몬 1장+ {basic_pct}% (멀리건율 {mulligan_pct}%)\n"
        f"- {analysis.deck_format} 적법성 체크: {violation_note}\n"
        f"- 주요 카드 목록: {', '.join(card_list[:22])}\n"
        "사탕 진화/볼 서치 안정성, 에너지 비율, 프라이즈 아웃 대비, 그리고 현재 스탠다드 메타 대비 개선 포인트를 추천해줘."
    )
