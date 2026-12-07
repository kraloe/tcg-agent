from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.ingestion.chunker import _sanitize_metadata


def _split_onepiece_segments(desc: str) -> list[tuple[str, str]]:
    """Split One Piece card text into condition/trigger/effect chunks."""
    if not (desc or "").strip():
        return []
    segments: list[tuple[str, str]] = []
    for raw_line in re.split(r"\n+|(?=\[(?:등장|어택|기동|카운터|트리거|DON|속공|블로커|On Play|When Attacking|Activate|Counter|Trigger))", desc):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[트리거") or line.lower().startswith("[trigger"):
            segments.append(("trigger", line))
        elif line.startswith("[카운터") or line.lower().startswith("[counter"):
            segments.append(("counter", line))
        else:
            segments.append(("effect", line))
    return segments


def chunk_onepiece_card(card: dict[str, Any]) -> list[Document]:
    """Convert an OPCG card dictionary into semantic Documents (summary + ability/effect segments)."""
    card_id = str(card.get("card_id") or "").strip().upper()
    name_kr = str(card.get("name_kr") or "").strip()
    name_en = str(card.get("name_en") or "").strip()
    base_name = name_kr or name_en or card_id or "Unknown OPCG Card"
    display_name = f"{base_name} ({card_id})" if card_id and card_id not in base_name else base_name

    card_type = str(card.get("card_type") or "Character").strip()
    colors = card.get("colors") or []
    cost = int(card.get("cost") or 0)
    power = int(card.get("power") or 0)
    counter = int(card.get("counter") or 0)
    life = int(card.get("life") or 0)
    traits = str(card.get("traits") or "").strip()
    ban_status = str(card.get("ban_status") or "Unlimited").strip()
    desc = str(card.get("desc") or "").strip()
    image_url = str(card.get("image_url") or "").strip()

    base_meta = {
        "game": "onepiece",
        "source_type": "card",
        "card_id": card_id,
        "card_name": display_name,
        "card_name_en": name_en,
        "card_type": card_type,
        "colors": colors,
        "cost": cost,
        "power": power,
        "counter": counter,
        "life": life,
        "traits": traits,
        "ban_status": ban_status,
        "image_url": image_url,
    }

    stat_parts = [f"구분: {card_type}", f"색상: {'/'.join(str(c) for c in colors) or 'Unknown'}"]
    if card_type == "Leader":
        stat_parts.append(f"라이프: {life}")
    else:
        stat_parts.append(f"코스트: {cost}")
    if power > 0 or card_type in ("Leader", "Character"):
        stat_parts.append(f"파워: {power}")
    if card_type == "Character":
        stat_parts.append(f"카운터: +{counter}")
    if traits:
        stat_parts.append(f"특징: {traits}")
    stat_parts.append(f"금제: {ban_status}")

    summary_text = (
        f"[원피스 카드 요약] {display_name}"
        + (f" / {name_en}" if name_en and name_en != base_name else "")
        + "\n"
        + " | ".join(stat_parts)
        + f"\n효과 텍스트: {desc}"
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
            "condition": "발동 조건/타이밍",
            "cost": "코스트",
            "effect": "카드 효과",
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
        for role_key, segment_text in _split_onepiece_segments(desc):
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


def chunk_onepiece_ruling(ruling: dict[str, Any]) -> list[Document]:
    """Convert an OPCG official ruling Q&A entry into a Document."""
    title = str(ruling.get("title") or "").strip()
    source = str(ruling.get("source") or "원피스 공식 룰").strip()
    related_cards = ruling.get("related_cards") or []
    question = str(ruling.get("question") or "").strip()
    answer = str(ruling.get("answer") or "").strip()
    keywords = ruling.get("keywords") or []

    content = (
        f"[원피스 공식 룰] {title}\n"
        f"출처: {source}\n"
        f"관련 카드: {', '.join(related_cards)}\n"
        f"질문: {question}\n"
        f"판정: {answer}"
    )

    metadata = _sanitize_metadata(
        {
            "game": "onepiece",
            "source_type": "ruling",
            "ruling_id": ruling.get("id", ""),
            "title": title,
            "source": source,
            "related_cards": related_cards,
            "keywords": keywords,
            "chunk_type": "ruling",
            "card_name": ", ".join(related_cards[:2]) if related_cards else title,
            "ban_status": "",
        }
    )
    return [Document(page_content=content, metadata=metadata)]


def load_and_chunk_onepiece_all(raw_dir: Path) -> tuple[list[Document], dict[str, int]]:
    """Load One Piece Korean seed data and optional OPTCG JSON, deduplicate, and chunk."""
    seed_path = raw_dir / "kr_seed_cards_rulings.json"
    if not seed_path.exists():
        raise FileNotFoundError(f"One Piece seed file not found: {seed_path}")

    with seed_path.open("r", encoding="utf-8") as f:
        seed_data = json.load(f)

    seed_cards: list[dict[str, Any]] = seed_data.get("cards", [])
    seed_rulings: list[dict[str, Any]] = seed_data.get("rulings", [])

    merged_cards = [dict(card) for card in seed_cards]
    seed_by_key = {
        str(card.get("card_id") or card.get("name_en") or "").strip().lower(): card
        for card in merged_cards
        if card.get("card_id") or card.get("name_en")
    }
    seen_keys = set(seed_by_key.keys())

    optcg_path = raw_dir / "optcg_cards.json"
    api_added_count = 0
    if optcg_path.exists():
        with optcg_path.open("r", encoding="utf-8") as f:
            optcg_data = json.load(f)
        for card in optcg_data.get("cards", []):
            key = str(card.get("card_id") or card.get("name_en") or "").strip().lower()
            if key and key in seen_keys:
                existing = seed_by_key.get(key)
                if existing is not None:
                    for field in ("image_url", "traits", "trigger"):
                        if not existing.get(field) and card.get(field):
                            existing[field] = card[field]
                continue
            if key:
                seen_keys.add(key)
            merged_cards.append(card)
            api_added_count += 1

    documents: list[Document] = []
    for card in merged_cards:
        documents.extend(chunk_onepiece_card(card))
    for ruling in seed_rulings:
        documents.extend(chunk_onepiece_ruling(ruling))

    stats = {
        "seed_cards": len(seed_cards),
        "api_cards_added": api_added_count,
        "total_cards": len(merged_cards),
        "total_rulings": len(seed_rulings),
        "total_chunks": len(documents),
    }
    return documents, stats
