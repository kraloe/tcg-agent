from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import requests


class YGOPRODeckClient:
    """Client for fetching and normalizing Yu-Gi-Oh! card data from YGOPRODeck API v7."""

    BASE_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php"

    def __init__(self, timeout: int = 20, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()

    def fetch_cards(
        self,
        staple: bool = False,
        archetype: str | None = None,
        fname: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch cards from YGOPRODeck API and normalize them into internal schema."""
        params: dict[str, str] = {}
        if staple:
            params["staple"] = "yes"
        if archetype:
            params["archetype"] = archetype
        if fname:
            params["fname"] = fname

        response = self.session.get(self.BASE_URL, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        raw_cards = payload.get("data", [])
        if limit is not None and limit > 0:
            raw_cards = raw_cards[:limit]

        return [self.normalize_card(card) for card in raw_cards]

    @staticmethod
    def normalize_card(raw_card: dict[str, Any]) -> dict[str, Any]:
        """Normalize a raw YGOPRODeck card payload into the project's standard schema."""
        banlist_info = raw_card.get("banlist_info") or {}
        card_images = raw_card.get("card_images") or []
        image_url = card_images[0].get("image_url", "") if card_images else ""

        return {
            "name_en": str(raw_card.get("name", "")).strip(),
            "name_kr": "",
            "card_type": str(raw_card.get("type", "")).strip(),
            "race": str(raw_card.get("race", "")).strip(),
            "attribute": str(raw_card.get("attribute", "") or "").strip(),
            "level": int(raw_card.get("level") or raw_card.get("linkval") or 0),
            "atk": int(raw_card.get("atk") or 0),
            "def": int(raw_card.get("def") or 0),
            "archetype": str(raw_card.get("archetype", "") or "").strip(),
            "ban_ocg": str(banlist_info.get("ban_ocg", "Unlimited") or "Unlimited").strip(),
            "ban_tcg": str(banlist_info.get("ban_tcg", "Unlimited") or "Unlimited").strip(),
            "desc": str(raw_card.get("desc", "")).strip(),
            "image_url": str(image_url).strip(),
        }

    @staticmethod
    def save_cards(cards: list[dict[str, Any]], output_path: Path) -> Path:
        """Persist normalized cards as UTF-8 JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump({"cards": cards}, f, ensure_ascii=False, indent=2)
        return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Yu-Gi-Oh! card data from YGOPRODeck API v7.")
    parser.add_argument("--staples", action="store_true", help="Fetch tournament staple cards.")
    parser.add_argument("--archetype", type=str, default=None, help="Filter by archetype name.")
    parser.add_argument("--fname", type=str, default=None, help="Fuzzy search by English card name.")
    parser.add_argument("--limit", type=int, default=50, help="Maximum number of cards to save.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "raw" / "ygoprodeck_cards.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    staple = args.staples or (args.archetype is None and args.fname is None)
    client = YGOPRODeckClient()
    cards = client.fetch_cards(
        staple=staple,
        archetype=args.archetype,
        fname=args.fname,
        limit=args.limit,
    )
    saved_path = client.save_cards(cards, args.output)
    print(f"Saved {len(cards)} cards to {saved_path}")


if __name__ == "__main__":
    main()
