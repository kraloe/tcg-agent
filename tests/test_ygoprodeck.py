from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from src.ingestion.ygoprodeck import YGOPRODeckClient


def test_fetch_and_normalize_cards(tmp_path: Path) -> None:
    mock_payload = {
        "data": [
            {
                "name": "Ash Blossom & Joyous Spring",
                "type": "Tuner Monster",
                "race": "Zombie",
                "attribute": "FIRE",
                "level": 3,
                "atk": 0,
                "def": 1800,
                "archetype": None,
                "banlist_info": {"ban_ocg": "Unlimited", "ban_tcg": "Unlimited"},
                "desc": "When a card or effect is activated...",
                "card_images": [{"image_url": "https://images.ygoprodeck.com/images/cards/14558127.jpg"}],
            }
        ]
    }

    mock_response = MagicMock()
    mock_response.json.return_value = mock_payload
    mock_response.raise_for_status.return_value = None

    mock_session = MagicMock()
    mock_session.get.return_value = mock_response

    client = YGOPRODeckClient(session=mock_session)
    cards = client.fetch_cards(staple=True, limit=1)

    mock_session.get.assert_called_once()
    assert len(cards) == 1
    card = cards[0]
    assert card["name_en"] == "Ash Blossom & Joyous Spring"
    assert card["attribute"] == "FIRE"
    assert card["level"] == 3
    assert card["archetype"] == ""
    assert card["ban_ocg"] == "Unlimited"

    out_path = client.save_cards(cards, tmp_path / "cards.json")
    assert out_path.exists()
