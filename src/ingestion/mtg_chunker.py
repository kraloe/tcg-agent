from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.ingestion.chunker import _sanitize_metadata

_TRIGGER_PREFIX_RE = re.compile(r"^(when|whenever|at)\b", re.IGNORECASE)


def _split_mtg_abilities(desc: str) -> list[tuple[str, str]]:
    """Split MTG oracle text by paragraph/clause into activated, triggered, or effect segments."""
    if not (desc or "").strip():
        return []

    raw_lines = [line.strip() for line in re.split(r"\n+", desc) if line.strip()]
    segments: list[tuple[str, str]] = []
    for line in raw_lines:
        if ":" in line and not line.startswith("("):
            cost_part, eff_part = line.split(":", 1)
            if cost_part.strip() and eff_part.strip():
                segments.append(("activated", f"비용 [{cost_part.strip()}] → {eff_part.strip()}"))
                continue
        if _TRIGGER_PREFIX_RE.match(line) or "때마다" in line or "들어올 때" in line:
            segments.append(("triggered", line))
        else:
            segments.append(("effect", line))
    return [(kind, text) for kind, text in segments if text]


def chunk_mtg_card(card: dict[str, Any]) -> list[Document]:
    """Convert an MTG card dictionary into semantic Documents (summary + ability segments)."""
    name_kr = str(card.get("name_kr") or "").strip()
    name_en = str(card.get("name_en") or "").strip()
    display_name = name_kr or name_en or "Unknown MTG Card"
    mana_cost = str(card.get("mana_cost") or "").strip()
    cmc = float(card.get("cmc") or 0.0)
    colors = card.get("colors") or []
    color_identity = card.get("color_identity") or []
    card_type = str(card.get("card_type") or "").strip()
    power = str(card.get("power") or "").strip()
    toughness = str(card.get("toughness") or "").strip()
    keywords = card.get("keywords") or []
    legal_standard = str(card.get("legal_standard") or "not_legal").strip()
    legal_modern = str(card.get("legal_modern") or "not_legal").strip()
    legal_commander = str(card.get("legal_commander") or "not_legal").strip()
    desc = str(card.get("desc") or "").strip()
    image_url = str(card.get("image_url") or "").strip()

    base_meta = {
        "game": "mtg",
        "source_type": "card",
        "card_name": display_name,
        "card_name_en": name_en,
        "mana_cost": mana_cost,
        "cmc": cmc,
        "colors": colors,
        "color_identity": color_identity,
        "card_type": card_type,
        "keywords": keywords,
        "legal_standard": legal_standard,
        "legal_modern": legal_modern,
        "legal_commander": legal_commander,
        "image_url": image_url,
    }

    stat_parts = [f"유형: {card_type or 'Unknown'}"]
    if mana_cost:
        stat_parts.append(f"마나 비용: {mana_cost} (CMC {cmc:g})")
    else:
        stat_parts.append(f"CMC: {cmc:g}")
    if color_identity:
        stat_parts.append(f"색 정체성: {''.join(color_identity)}")
    if power or toughness:
        stat_parts.append(f"P/T: {power}/{toughness}")
    if keywords:
        stat_parts.append(f"키워드: {', '.join(str(k) for k in keywords)}")
    stat_parts.append(
        f"적법성(Standard/Modern/Commander): {legal_standard} / {legal_modern} / {legal_commander}"
    )

    summary_text = (
        f"[MTG 카드 요약] {display_name}"
        + (f" ({name_en})" if name_en and name_en != display_name else "")
        + "\n"
        + " | ".join(stat_parts)
        + f"\n오라클 텍스트: {desc}"
    )

    docs = [
        Document(
            page_content=summary_text,
            metadata=_sanitize_metadata({**base_meta, "chunk_type": "summary", "segment_role": "summary"}),
        )
    ]

    effect_parts = card.get("effect_parts")
    if isinstance(effect_parts, dict) and any(effect_parts.values()):
        role_labels = {
            "cost": "발동·활성화 비용",
            "trigger": "유발 조건",
            "effect": "오라클 효과",
        }
        for role_key, label in role_labels.items():
            segment_text = str(effect_parts.get(role_key) or "").strip()
            if not segment_text:
                continue
            docs.append(
                Document(
                    page_content=f"[{display_name} - {label}] {segment_text}",
                    metadata=_sanitize_metadata(
                        {
                            **base_meta,
                            "chunk_type": "effect_segment",
                            "segment_role": role_key,
                        }
                    ),
                )
            )
    else:
        for role_key, segment_text in _split_mtg_abilities(desc):
            docs.append(
                Document(
                    page_content=f"[{display_name} - {role_key}] {segment_text}",
                    metadata=_sanitize_metadata(
                        {
                            **base_meta,
                            "chunk_type": "effect_segment",
                            "segment_role": role_key,
                        }
                    ),
                )
            )

    return docs


def chunk_mtg_ruling(ruling: dict[str, Any]) -> list[Document]:
    """Convert an MTG Comprehensive Rules / Scryfall ruling Q&A entry into a Document."""
    title = str(ruling.get("title") or "").strip()
    source = str(ruling.get("source") or "MTG 공식 룰").strip()
    related_cards = ruling.get("related_cards") or []
    question = str(ruling.get("question") or "").strip()
    answer = str(ruling.get("answer") or "").strip()
    keywords = ruling.get("keywords") or []

    content = (
        f"[MTG 공식 룰] {title}\n"
        f"출처: {source}\n"
        f"관련 카드: {', '.join(related_cards)}\n"
        f"질문: {question}\n"
        f"판정: {answer}"
    )

    metadata = _sanitize_metadata(
        {
            "game": "mtg",
            "source_type": "ruling",
            "ruling_id": ruling.get("id", ""),
            "title": title,
            "source": source,
            "related_cards": related_cards,
            "keywords": keywords,
            "chunk_type": "ruling",
            "card_name": ", ".join(related_cards[:2]) if related_cards else title,
            "legal_standard": "",
            "legal_modern": "",
            "legal_commander": "",
        }
    )
    return [Document(page_content=content, metadata=metadata)]


def load_and_chunk_mtg_all(raw_dir: Path) -> tuple[list[Document], dict[str, int]]:
    """Load MTG Korean seed data and optional Scryfall JSON, deduplicate, and chunk."""
    seed_path = raw_dir / "kr_seed_cards_rulings.json"
    if not seed_path.exists():
        raise FileNotFoundError(f"MTG seed file not found: {seed_path}")

    with seed_path.open("r", encoding="utf-8") as f:
        seed_data = json.load(f)

    seed_cards: list[dict[str, Any]] = seed_data.get("cards", [])
    seed_rulings: list[dict[str, Any]] = seed_data.get("rulings", [])

    merged_cards = [dict(card) for card in seed_cards]
    seed_by_en = {
        str(card.get("name_en") or "").strip().lower(): card
        for card in merged_cards
        if card.get("name_en")
    }
    seen_en_names = set(seed_by_en.keys())

    scryfall_path = raw_dir / "scryfall_cards.json"
    api_added_count = 0
    if scryfall_path.exists():
        with scryfall_path.open("r", encoding="utf-8") as f:
            scryfall_data = json.load(f)
        for card in scryfall_data.get("cards", []):
            name_en_key = str(card.get("name_en") or "").strip().lower()
            if name_en_key and name_en_key in seen_en_names:
                existing = seed_by_en.get(name_en_key)
                if existing is not None:
                    for field in ("card_id", "image_url", "mana_cost", "legal_standard", "legal_modern", "legal_commander"):
                        if not existing.get(field) and card.get(field):
                            existing[field] = card[field]
                continue
            if name_en_key:
                seen_en_names.add(name_en_key)
            merged_cards.append(card)
            api_added_count += 1

    documents: list[Document] = []
    for card in merged_cards:
        documents.extend(chunk_mtg_card(card))
    for ruling in seed_rulings:
        documents.extend(chunk_mtg_ruling(ruling))

    stats = {
        "seed_cards": len(seed_cards),
        "api_cards_added": api_added_count,
        "total_cards": len(merged_cards),
        "total_rulings": len(seed_rulings),
        "total_chunks": len(documents),
    }
    return documents, stats
