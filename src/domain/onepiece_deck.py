from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.domain.deck import hypergeometric_at_least, hypergeometric_exact

_CODE_RE = re.compile(r"\b(?:OP|ST|EB|PRB)\d{2}-\d{3}\b", re.IGNORECASE)
_OPTCGSIM_LINE_RE = re.compile(r"^(\d+)\s*[xX×]\s*([A-Za-z0-9-]+)$")
_PREFIX_COUNT_RE = re.compile(r"^(\d+)\s*[xX×]?\s+(.+)$")
_SUFFIX_COUNT_RE = re.compile(r"^(.+?)\s*[xX×]\s*(\d+)$")

_SEARCHER_HINTS = ("nami", "나미", "op01-016", "perona", "brannew", "bonney")

SAMPLE_ONEPIECE_DECKS: dict[str, str] = {
    "Red Zoro": """# Leader
1xOP01-001

# Deck
4xOP01-016
4xOP01-006
4xST01-006
4xOP01-013
4xOP01-022
4xOP01-015
4xOP01-025
4xST01-012
4xOP02-013
4xOP02-004
2xOP09-004
4xOP01-029
4xST01-015
""",
    "Red Shanks": """# Leader
1xOP09-001

# Deck
4xOP01-016
4xOP01-006
4xST01-006
4xOP01-013
4xOP01-022
4xOP01-015
4xOP01-025
4xST01-012
4xOP02-013
4xOP02-004
4xOP09-004
4xOP01-029
2xST01-015
""",
}


class OnePieceDeckCardRow(BaseModel):
    """Normalized row describing one card entry in a parsed One Piece decklist."""

    section: Literal["leader", "main"]
    query: str
    card_id: str = ""
    display_name: str
    name_en: str = ""
    card_type: str = "Unknown"
    colors: list[str] = Field(default_factory=list)
    cost: int = 0
    power: int = 0
    counter: int = 0
    ban_status: str = "Unlimited"
    count: int = 1
    violation: bool = False
    violation_reason: str = ""
    matched: bool = False
    image_url: str = ""


class OnePieceDeckAnalysis(BaseModel):
    """Complete One Piece Card Game 1-Leader + 50-Main deck legality, counter & DON!! analysis."""

    leader_count: int = 0
    main_count: int = 0
    don_count: int = 10
    leader_name: str = ""
    leader_colors: list[str] = Field(default_factory=list)
    character_count: int = 0
    event_count: int = 0
    stage_count: int = 0
    blocker_count: int = 0
    trigger_count: int = 0
    counter_2000_count: int = 0
    counter_1000_count: int = 0
    counter_0_count: int = 0
    cost_curve: dict[str, int] = Field(default_factory=dict)
    legality_violations: list[str] = Field(default_factory=list)
    size_warnings: list[str] = Field(default_factory=list)
    unknown_names: list[str] = Field(default_factory=list)
    cards: list[OnePieceDeckCardRow] = Field(default_factory=list)
    opening_5: dict[str, float] = Field(default_factory=dict)


def parse_onepiece_decklist(content: str) -> dict[str, list[tuple[str, int]]]:
    """Parse OPTCGSim (`1xOP01-001`, `4xOP01-016`) or flexible Korean/English decklist lines."""
    sections: dict[str, list[tuple[str, int]]] = {"leader": [], "main": []}
    current: str | None = None

    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower in ("# leader", "#leader", "leader", "리더"):
            current = "leader"
            continue
        if lower in ("# deck", "#deck", "# main", "deck", "main", "메인", "메인 덱"):
            current = "main"
            continue
        if line.startswith("#") or line.startswith("//") or line.startswith("!"):
            continue

        count = 1
        token = line
        if m := _OPTCGSIM_LINE_RE.match(line):
            count = max(1, min(int(m.group(1)), 50))
            token = m.group(2).strip().upper()
        elif m := _PREFIX_COUNT_RE.match(line):
            count = max(1, min(int(m.group(1)), 50))
            token = m.group(2).strip()
        elif m := _SUFFIX_COUNT_RE.match(line):
            token = m.group(1).strip()
            count = max(1, min(int(m.group(2)), 50))

        target_section = current or "main"
        if current is None and not sections["leader"] and count == 1 and _CODE_RE.fullmatch(token):
            # If user didn't put a header and starts with 1xCODE, wait to classify by catalog later
            target_section = "main"

        if token:
            sections[target_section].append((token, count))

    return sections


def compute_onepiece_opening_hand_metrics(
    deck_size: int,
    searchers: int,
    counter_2000: int,
    bricks: int,
    early_plays: int,
    hand_size: int = 5,
) -> dict[str, float]:
    """Compute key One Piece 5-card opening hand hypergeometric probabilities."""
    eff_deck = max(deck_size, 5)
    searcher_1plus = hypergeometric_at_least(eff_deck, searchers, hand_size, min_hits=1)
    counter_2000_1plus = hypergeometric_at_least(eff_deck, counter_2000, hand_size, min_hits=1)
    early_play_1plus = hypergeometric_at_least(eff_deck, early_plays, hand_size, min_hits=1)
    brick_3plus_risk = hypergeometric_at_least(eff_deck, bricks, hand_size, min_hits=3)
    return {
        "searcher_1plus": round(searcher_1plus, 4),
        "counter_2000_1plus": round(counter_2000_1plus, 4),
        "early_play_1plus": round(early_play_1plus, 4),
        "brick_3plus_risk": round(brick_3plus_risk, 4),
    }


def _build_onepiece_lookup(
    catalog_cards: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_code: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for card in catalog_cards:
        cid = str(card.get("card_id") or "").strip().upper()
        if cid and cid not in by_code:
            by_code[cid] = card
        for field in ("name_kr", "name_en"):
            val = str(card.get(field) or "").strip().lower()
            if val and val not in by_name:
                by_name[val] = card
    return by_code, by_name


def analyze_onepiece_deck(
    raw_input: str,
    catalog_cards: list[dict[str, Any]],
) -> OnePieceDeckAnalysis:
    """Analyze a One Piece decklist for 1 Leader + 50 Main legality, Leader color identity, banlist, and counters."""
    by_code, by_name = _build_onepiece_lookup(catalog_cards)
    parsed = parse_onepiece_decklist(raw_input)

    grouped: dict[tuple[str, str], int] = Counter()
    for sec in ("leader", "main"):
        for query, count in parsed.get(sec, []):
            grouped[(sec, query)] += count

    rows: list[OnePieceDeckCardRow] = []
    unknown_names: list[str] = []
    total_copies_by_identity: Counter[str] = Counter()

    for (sec, query), count in grouped.items():
        code_match = _CODE_RE.search(query)
        matched_card: dict[str, Any] | None = None
        if code_match:
            matched_card = by_code.get(code_match.group(0).upper())
        if matched_card is None:
            q_low = query.strip().lower()
            matched_card = by_name.get(q_low)
            if matched_card is None:
                for name_key, candidate in by_name.items():
                    if q_low == name_key or q_low in name_key:
                        matched_card = candidate
                        break

        if matched_card is not None:
            cid = str(matched_card.get("card_id") or "").strip().upper()
            name_kr = str(matched_card.get("name_kr") or "").strip()
            name_en = str(matched_card.get("name_en") or "").strip()
            display_name = name_kr or name_en or query
            card_type = str(matched_card.get("card_type") or "Character").strip()
            colors = [str(c) for c in (matched_card.get("colors") or [])]
            cost = int(matched_card.get("cost") or 0)
            power = int(matched_card.get("power") or 0)
            counter = int(matched_card.get("counter") or 0)
            ban_status = str(matched_card.get("ban_status") or "Unlimited").strip()
            image_url = str(matched_card.get("image_url") or "")
            is_matched = True
            resolved_sec: Literal["leader", "main"] = (
                "leader" if (sec == "leader" or card_type == "Leader") else "main"
            )
        else:
            cid = code_match.group(0).upper() if code_match else ""
            display_name = query
            name_en = ""
            card_type = "Unknown"
            colors = []
            cost = 0
            power = 0
            counter = 0
            ban_status = "Unlimited"
            image_url = ""
            is_matched = False
            resolved_sec = "leader" if sec == "leader" else "main"
            unknown_names.append(query)

        identity_key = (cid or name_en or display_name).lower()
        if resolved_sec == "main":
            total_copies_by_identity[identity_key] += count

        rows.append(
            OnePieceDeckCardRow(
                section=resolved_sec,
                query=query,
                card_id=cid,
                display_name=display_name,
                name_en=name_en,
                card_type=card_type,
                colors=colors,
                cost=cost,
                power=power,
                counter=counter,
                ban_status=ban_status,
                count=count,
                matched=is_matched,
                image_url=image_url,
            )
        )

    leader_rows = [r for r in rows if r.section == "leader"]
    leader_count = sum(r.count for r in leader_rows)
    leader_name = leader_rows[0].display_name if leader_rows else ""
    leader_colors_set: set[str] = set()
    for lr in leader_rows:
        leader_colors_set.update(c.lower() for c in lr.colors)
    leader_colors = sorted({c for lr in leader_rows for c in lr.colors})

    violations: list[str] = []
    seen_violation_keys: set[str] = set()

    for row in rows:
        reasons: list[str] = []
        identity_key = (row.card_id or row.name_en or row.display_name).lower()

        if row.ban_status.lower() == "banned":
            reasons.append("금지(Banned) 지정 카드")
        if row.section == "main":
            combined = total_copies_by_identity[identity_key]
            if combined > 4:
                reasons.append(f"동일 카드번호/카드명 최대 4장 제한 초과 (현재 {combined}장)")
            if leader_colors_set and row.colors:
                card_colors_lower = {c.lower() for c in row.colors}
                if not card_colors_lower.issubset(leader_colors_set):
                    reasons.append(
                        f"리더 색상({', '.join(leader_colors)}) 불일치 ({', '.join(row.colors)})"
                    )

        if reasons:
            row.violation = True
            row.violation_reason = "; ".join(reasons)
            if identity_key not in seen_violation_keys:
                seen_violation_keys.add(identity_key)
                violations.append(f"{row.display_name} ({row.card_id or '-'}): {row.violation_reason}")

    main_rows = [r for r in rows if r.section == "main"]
    main_count = sum(r.count for r in main_rows)
    character_count = sum(r.count for r in main_rows if r.card_type == "Character")
    event_count = sum(r.count for r in main_rows if r.card_type == "Event")
    stage_count = sum(r.count for r in main_rows if r.card_type == "Stage")

    counter_2000_count = sum(r.count for r in main_rows if r.counter >= 2000)
    counter_1000_count = sum(r.count for r in main_rows if r.counter == 1000)
    counter_0_count = sum(r.count for r in main_rows if r.counter == 0)

    blocker_count = 0
    trigger_count = 0
    searcher_count = 0
    early_play_count = 0
    cost_curve = {"0-1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8+": 0}

    catalog_by_key = {**{k.lower(): v for k, v in by_code.items()}, **by_name}
    for r in main_rows:
        bucket = "0-1" if r.cost <= 1 else ("8+" if r.cost >= 8 else str(r.cost))
        cost_curve[bucket] += r.count
        if r.cost <= 3 and r.card_type == "Character":
            early_play_count += r.count

        name_blob = f"{r.card_id} {r.display_name} {r.name_en}".lower()
        if any(h in name_blob for h in _SEARCHER_HINTS):
            searcher_count += r.count

        cat_card = catalog_by_key.get((r.card_id or r.name_en or r.display_name).lower()) or {}
        desc_text = str(cat_card.get("desc") or "")
        trig_text = str(cat_card.get("trigger") or "")
        if "[블로커]" in desc_text or "[blocker]" in desc_text.lower():
            blocker_count += r.count
        if trig_text or "[트리거]" in desc_text or "[trigger]" in desc_text.lower():
            trigger_count += r.count

    size_warnings: list[str] = []
    if leader_count != 1:
        size_warnings.append(f"리더 카드는 정확히 1장이어야 합니다 (현재 {leader_count}장).")
    if main_count > 0 and main_count != 50:
        size_warnings.append(f"메인 덱은 정확히 50장이어야 합니다 (현재 {main_count}장).")

    opening_5 = compute_onepiece_opening_hand_metrics(
        deck_size=main_count if main_count >= 5 else 50,
        searchers=searcher_count,
        counter_2000=counter_2000_count,
        bricks=counter_0_count,
        early_plays=early_play_count,
        hand_size=5,
    )

    return OnePieceDeckAnalysis(
        leader_count=leader_count,
        main_count=main_count,
        don_count=10,
        leader_name=leader_name,
        leader_colors=leader_colors,
        character_count=character_count,
        event_count=event_count,
        stage_count=stage_count,
        blocker_count=blocker_count,
        trigger_count=trigger_count,
        counter_2000_count=counter_2000_count,
        counter_1000_count=counter_1000_count,
        counter_0_count=counter_0_count,
        cost_curve=cost_curve,
        legality_violations=violations,
        size_warnings=size_warnings,
        unknown_names=sorted(set(unknown_names)),
        cards=rows,
        opening_5=opening_5,
    )


def build_onepiece_deck_coach_prompt(analysis: OnePieceDeckAnalysis) -> str:
    """Build a focused One Piece Card Game coaching prompt from OnePieceDeckAnalysis."""
    main_cards = [f"{r.display_name}({r.card_id}) x{r.count}" for r in analysis.cards if r.section == "main"]
    violation_note = (
        "; ".join(analysis.legality_violations)
        if analysis.legality_violations
        else "리더 색상·4장 제한·금제 위반 없음"
    )
    search_pct = round(analysis.opening_5.get("searcher_1plus", 0.0) * 100, 1)
    c2k_pct = round(analysis.opening_5.get("counter_2000_1plus", 0.0) * 100, 1)

    return (
        f"내 원피스 카드게임 덱 구성을 진단해줘.\n"
        f"- 리더: {analysis.leader_name or '미지정'} ({'/'.join(analysis.leader_colors) or '-'})\n"
        f"- 덱 규모: 리더 {analysis.leader_count}장 / 메인 {analysis.main_count}장 / DON!! 10장\n"
        f"- 카드 유형: 캐릭터 {analysis.character_count} · 이벤트 {analysis.event_count} · 스테이지 {analysis.stage_count}\n"
        f"- 카운터 구성: +2000 {analysis.counter_2000_count}장 · +1000 {analysis.counter_1000_count}장 · 카운터리스(브릭) {analysis.counter_0_count}장\n"
        f"- 첫 패 5장 확률: 서처 1장+ {search_pct}%, 2000카운터 1장+ {c2k_pct}%\n"
        f"- 규정 체크: {violation_note}\n"
        f"- 주요 카드: {', '.join(main_cards[:20])}\n"
        "코스트 커브, 2000카운터/브릭 비율, 블로커 및 속공 밸런스, 그리고 현 메타 대비 개선 포인트를 추천해줘."
    )
