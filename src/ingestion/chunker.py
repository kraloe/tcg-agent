from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure all metadata values conform to Chroma's primitive type restrictions."""
    clean: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            clean[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, (list, tuple, set)):
            clean[key] = ", ".join(str(item) for item in value if item is not None)
        else:
            clean[key] = str(value)
    return clean


def _split_psct_clauses(desc: str) -> list[tuple[str, str]]:
    """Split English PSCT text into semantic segments (condition/cost/effect)."""
    if not desc.strip():
        return []

    raw_clauses = [part.strip() for part in re.split(r"(?<=[.!●])\s+|\n+", desc) if part.strip()]
    segments: list[tuple[str, str]] = []
    for clause in raw_clauses:
        if ":" in clause and ";" in clause:
            cond_part, rest = clause.split(":", 1)
            cost_part, eff_part = rest.split(";", 1)
            segments.append(("condition", cond_part.strip()))
            segments.append(("cost", cost_part.strip()))
            segments.append(("effect", eff_part.strip()))
        elif ":" in clause:
            cond_part, eff_part = clause.split(":", 1)
            segments.append(("condition", cond_part.strip()))
            segments.append(("effect", eff_part.strip()))
        elif ";" in clause:
            cost_part, eff_part = clause.split(";", 1)
            segments.append(("cost", cost_part.strip()))
            segments.append(("effect", eff_part.strip()))
        else:
            segments.append(("effect", clause))

    return [(kind, text) for kind, text in segments if text]


def chunk_card(card: dict[str, Any]) -> list[Document]:
    """Convert a card dictionary into semantic Documents (summary + condition/cost/effect)."""
    name_kr = str(card.get("name_kr") or "").strip()
    name_en = str(card.get("name_en") or "").strip()
    display_name = name_kr or name_en or "Unknown Card"
    card_type = str(card.get("card_type") or "").strip()
    race = str(card.get("race") or "").strip()
    attribute = str(card.get("attribute") or "").strip()
    level = int(card.get("level") or 0)
    atk = int(card.get("atk") or 0)
    defense = int(card.get("def") or 0)
    archetype = str(card.get("archetype") or "").strip()
    ban_ocg = str(card.get("ban_ocg") or "Unlimited").strip()
    ban_tcg = str(card.get("ban_tcg") or "Unlimited").strip()
    desc = str(card.get("desc") or "").strip()
    image_url = str(card.get("image_url") or "").strip()

    base_meta = {
        "source_type": "card",
        "card_name": display_name,
        "card_name_en": name_en,
        "card_type": card_type,
        "race": race,
        "attribute": attribute,
        "level": level,
        "atk": atk,
        "def": defense,
        "archetype": archetype,
        "ban_ocg": ban_ocg,
        "ban_tcg": ban_tcg,
        "image_url": image_url,
    }

    stat_parts = [f"종류: {card_type}"]
    if race:
        stat_parts.append(f"종족/세부: {race}")
    if attribute:
        stat_parts.append(f"속성: {attribute}")
    if level:
        stat_parts.append(f"레벨/링크: {level}")
    if "Monster" in card_type:
        stat_parts.append(f"ATK {atk} / DEF {defense}")
    if archetype:
        stat_parts.append(f"카드군: {archetype}")
    stat_parts.append(f"금제(OCG/TCG): {ban_ocg} / {ban_tcg}")

    summary_text = (
        f"[카드 요약] {display_name}"
        + (f" ({name_en})" if name_en and name_en != display_name else "")
        + "\n"
        + " | ".join(stat_parts)
        + f"\n전문 텍스트: {desc}"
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
            "condition": "발동 조건",
            "cost": "발동 코스트/대상",
            "effect": "효과 처리",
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
        for role_key, segment_text in _split_psct_clauses(desc):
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


def chunk_ruling(ruling: dict[str, Any]) -> list[Document]:
    """Convert an official ruling/Q&A entry into a Document."""
    title = str(ruling.get("title") or "").strip()
    source = str(ruling.get("source") or "공식 재정").strip()
    related_cards = ruling.get("related_cards") or []
    question = str(ruling.get("question") or "").strip()
    answer = str(ruling.get("answer") or "").strip()
    keywords = ruling.get("keywords") or []

    content = (
        f"[공식 재정] {title}\n"
        f"출처: {source}\n"
        f"관련 카드: {', '.join(related_cards)}\n"
        f"질문: {question}\n"
        f"판정: {answer}"
    )

    metadata = _sanitize_metadata(
        {
            "source_type": "ruling",
            "ruling_id": ruling.get("id", ""),
            "title": title,
            "source": source,
            "related_cards": related_cards,
            "keywords": keywords,
            "chunk_type": "ruling",
            "card_name": ", ".join(related_cards[:2]) if related_cards else title,
            "ban_ocg": "",
            "ban_tcg": "",
        }
    )
    return [Document(page_content=content, metadata=metadata)]


def load_and_chunk_all(raw_dir: Path) -> tuple[list[Document], dict[str, int]]:
    """Load Korean seed data and optional YGOPRODeck JSON, merge without duplicates, and chunk."""
    seed_path = raw_dir / "kr_seed_cards_rulings.json"
    if not seed_path.exists():
        raise FileNotFoundError(f"Seed file not found: {seed_path}")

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

    ygo_path = raw_dir / "ygoprodeck_cards.json"
    api_added_count = 0
    if ygo_path.exists():
        with ygo_path.open("r", encoding="utf-8") as f:
            ygo_data = json.load(f)
        for card in ygo_data.get("cards", []):
            name_en_key = str(card.get("name_en") or "").strip().lower()
            if name_en_key and name_en_key in seen_en_names:
                existing = seed_by_en.get(name_en_key)
                if existing is not None:
                    if not existing.get("image_url") and card.get("image_url"):
                        existing["image_url"] = str(card["image_url"]).strip()
                    if not existing.get("archetype") and card.get("archetype"):
                        existing["archetype"] = str(card["archetype"]).strip()
                continue
            if name_en_key:
                seen_en_names.add(name_en_key)
            merged_cards.append(card)
            api_added_count += 1

    documents: list[Document] = []
    for card in merged_cards:
        documents.extend(chunk_card(card))
    for ruling in seed_rulings:
        documents.extend(chunk_ruling(ruling))

    stats = {
        "seed_cards": len(seed_cards),
        "api_cards_added": api_added_count,
        "total_cards": len(merged_cards),
        "total_rulings": len(seed_rulings),
        "total_chunks": len(documents),
    }
    return documents, stats
