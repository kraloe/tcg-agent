from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.chunker import chunk_card, chunk_ruling, load_and_chunk_all

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
SEED_PATH = RAW_DIR / "kr_seed_cards_rulings.json"


def test_seed_data_integrity() -> None:
    with SEED_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cards = data["cards"]
    rulings = data["rulings"]

    assert len(cards) >= 25
    assert len(rulings) >= 10

    names_kr = {card["name_kr"] for card in cards}
    for required in ["무덤의 지명자", "하루 우라라", "증식의 G", "D.D. 크로우", "죽은 자의 소생"]:
        assert required in names_kr

    # Ensure card text uses official terminology rather than player slang
    for card in cards:
        desc = card["desc"]
        assert "패트랩" not in desc
        assert "케어" not in desc
        assert "무덤 부활" not in desc


def test_chunk_card_semantic_segments_and_chroma_metadata() -> None:
    with SEED_PATH.open("r", encoding="utf-8") as f:
        cards = json.load(f)["cards"]

    called_by = next(c for c in cards if c["name_kr"] == "무덤의 지명자")
    docs = chunk_card(called_by)

    assert len(docs) == 4  # summary + condition + cost + effect
    assert docs[0].metadata["chunk_type"] == "summary"
    segment_roles = [d.metadata["segment_role"] for d in docs[1:]]
    assert segment_roles == ["condition", "cost", "effect"]

    for doc in docs:
        for val in doc.metadata.values():
            assert isinstance(val, (str, int, float, bool))


def test_chunk_ruling_and_merge(tmp_path: Path) -> None:
    with SEED_PATH.open("r", encoding="utf-8") as f:
        seed_data = json.load(f)

    ruling_docs = chunk_ruling(seed_data["rulings"][0])
    assert len(ruling_docs) == 1
    assert ruling_docs[0].metadata["source_type"] == "ruling"
    assert isinstance(ruling_docs[0].metadata["related_cards"], str)

    # Copy seed and add ygoprodeck_cards.json with 1 duplicate + 1 new card
    (tmp_path / "kr_seed_cards_rulings.json").write_text(
        json.dumps(seed_data, ensure_ascii=False), encoding="utf-8"
    )
    api_cards = {
        "cards": [
            {
                "name_en": "Called by the Grave",
                "name_kr": "",
                "card_type": "Spell Card",
                "race": "Quick-Play",
                "attribute": "",
                "level": 0,
                "atk": 0,
                "def": 0,
                "archetype": "",
                "ban_ocg": "Semi-Limited",
                "ban_tcg": "Limited",
                "desc": "Duplicate should be skipped.",
            },
            {
                "name_en": "Dark Ruler No More",
                "name_kr": "",
                "card_type": "Spell Card",
                "race": "Normal",
                "attribute": "",
                "level": 0,
                "atk": 0,
                "def": 0,
                "archetype": "",
                "ban_ocg": "Unlimited",
                "ban_tcg": "Unlimited",
                "desc": "Neither player can activate monster effects in response to this card's activation.",
            },
        ]
    }
    (tmp_path / "ygoprodeck_cards.json").write_text(
        json.dumps(api_cards, ensure_ascii=False), encoding="utf-8"
    )

    docs, stats = load_and_chunk_all(tmp_path)
    assert stats["api_cards_added"] == 1
    assert stats["total_cards"] == stats["seed_cards"] + 1
    assert stats["total_chunks"] == len(docs)
