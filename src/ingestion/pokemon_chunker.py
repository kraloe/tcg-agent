from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.ingestion.chunker import _sanitize_metadata


def _split_pokemon_segments(desc: str) -> list[tuple[str, str]]:
    """Split Pokémon card text into ability, attack, and effect segments."""
    if not (desc or "").strip():
        return []

    segments: list[tuple[str, str]] = []
    for raw_line in re.split(r"\n+", desc):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[특성") or line.lower().startswith("[ability"):
            segments.append(("ability", line))
        elif line.startswith("[기술") or line.lower().startswith("[attack"):
            segments.append(("attack", line))
        else:
            segments.append(("effect", line))
    return segments


def chunk_pokemon_card(card: dict[str, Any]) -> list[Document]:
    """Convert a Pokémon card dictionary into semantic Documents (summary + ability/attack/effect)."""
    name_kr = str(card.get("name_kr") or "").strip()
    name_en = str(card.get("name_en") or "").strip()
    display_name = name_kr or name_en or "Unknown Pokémon Card"
    supertype = str(card.get("supertype") or "Pokémon").strip()
    subtypes = card.get("subtypes") or []
    hp = int(card.get("hp") or 0)
    types = card.get("types") or []
    reg = str(card.get("regulation_mark") or "").strip()
    legal_standard = str(card.get("legal_standard") or "not_legal").strip()
    legal_expanded = str(card.get("legal_expanded") or "not_legal").strip()
    desc = str(card.get("desc") or "").strip()
    image_url = str(card.get("image_url") or "").strip()

    base_meta = {
        "game": "pokemon",
        "source_type": "card",
        "card_name": display_name,
        "card_name_en": name_en,
        "supertype": supertype,
        "subtypes": subtypes,
        "hp": hp,
        "types": types,
        "regulation_mark": reg,
        "legal_standard": legal_standard,
        "legal_expanded": legal_expanded,
        "image_url": image_url,
    }

    stat_parts = [f"구분: {supertype}"]
    if subtypes:
        stat_parts.append(f"세부: {', '.join(str(s) for s in subtypes)}")
    if hp > 0:
        stat_parts.append(f"HP: {hp}")
    if types:
        stat_parts.append(f"타입: {', '.join(str(t) for t in types)}")
    if reg:
        stat_parts.append(f"레귤레이션: {reg}")
    stat_parts.append(f"적법성(Standard/Expanded): {legal_standard} / {legal_expanded}")

    summary_text = (
        f"[포켓몬 카드 요약] {display_name}"
        + (f" ({name_en})" if name_en and name_en != display_name else "")
        + "\n"
        + " | ".join(stat_parts)
        + f"\n카드 텍스트: {desc}"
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
            "ability": "특성",
            "attack": "기술",
            "effect": "카드 효과/규칙",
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
        for role_key, segment_text in _split_pokemon_segments(desc):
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


def chunk_pokemon_ruling(ruling: dict[str, Any]) -> list[Document]:
    """Convert a Pokémon TCG official ruling Q&A entry into a Document."""
    title = str(ruling.get("title") or "").strip()
    source = str(ruling.get("source") or "포켓몬 공식 룰").strip()
    related_cards = ruling.get("related_cards") or []
    question = str(ruling.get("question") or "").strip()
    answer = str(ruling.get("answer") or "").strip()
    keywords = ruling.get("keywords") or []

    content = (
        f"[포켓몬 공식 룰] {title}\n"
        f"출처: {source}\n"
        f"관련 카드: {', '.join(related_cards)}\n"
        f"질문: {question}\n"
        f"판정: {answer}"
    )

    metadata = _sanitize_metadata(
        {
            "game": "pokemon",
            "source_type": "ruling",
            "ruling_id": ruling.get("id", ""),
            "title": title,
            "source": source,
            "related_cards": related_cards,
            "keywords": keywords,
            "chunk_type": "ruling",
            "card_name": ", ".join(related_cards[:2]) if related_cards else title,
            "legal_standard": "",
            "legal_expanded": "",
        }
    )
    return [Document(page_content=content, metadata=metadata)]


def load_and_chunk_pokemon_all(raw_dir: Path) -> tuple[list[Document], dict[str, int]]:
    """Load Pokémon Korean seed data and optional TCGdex JSON, deduplicate, and chunk."""
    seed_path = raw_dir / "kr_seed_cards_rulings.json"
    if not seed_path.exists():
        raise FileNotFoundError(f"Pokémon seed file not found: {seed_path}")

    with seed_path.open("r", encoding="utf-8") as f:
        seed_data = json.load(f)

    seed_cards: list[dict[str, Any]] = seed_data.get("cards", [])
    seed_rulings: list[dict[str, Any]] = seed_data.get("rulings", [])

    merged_cards = [dict(card) for card in seed_cards]
    seed_by_key = {
        str(card.get("name_en") or card.get("name_kr") or "").strip().lower(): card
        for card in merged_cards
        if card.get("name_en") or card.get("name_kr")
    }
    seen_keys = set(seed_by_key.keys())

    tcgdex_path = raw_dir / "tcgdex_cards.json"
    api_added_count = 0
    if tcgdex_path.exists():
        with tcgdex_path.open("r", encoding="utf-8") as f:
            tcgdex_data = json.load(f)
        for card in tcgdex_data.get("cards", []):
            key = str(card.get("name_en") or card.get("name_kr") or "").strip().lower()
            if key and key in seen_keys:
                existing = seed_by_key.get(key)
                if existing is not None:
                    for field in ("card_id", "image_url", "hp", "regulation_mark", "legal_standard", "legal_expanded"):
                        if not existing.get(field) and card.get(field):
                            existing[field] = card[field]
                continue
            if key:
                seen_keys.add(key)
            merged_cards.append(card)
            api_added_count += 1

    documents: list[Document] = []
    for card in merged_cards:
        documents.extend(chunk_pokemon_card(card))
    for ruling in seed_rulings:
        documents.extend(chunk_pokemon_ruling(ruling))

    stats = {
        "seed_cards": len(seed_cards),
        "api_cards_added": api_added_count,
        "total_cards": len(merged_cards),
        "total_rulings": len(seed_rulings),
        "total_chunks": len(documents),
    }
    return documents, stats
