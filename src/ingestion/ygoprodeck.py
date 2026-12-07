from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import requests
from langchain_core.documents import Document

from src.graph.glossary import KR_TO_EN_CARD_ALIASES
from src.observability.logging_config import get_logger

logger = get_logger(__name__)

_ASCII_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\"\-: ]{2,40}")


def _extract_live_lookup_terms(query: str) -> list[str]:
    """Extract candidate English card names from Korean aliases or ASCII phrases in `query`."""
    clean = (query or "").strip()
    if not clean:
        return []

    terms: list[str] = []
    seen: set[str] = set()
    lower = clean.lower()

    for kr_name, en_name in KR_TO_EN_CARD_ALIASES.items():
        if kr_name.lower() in lower:
            key = en_name.lower()
            if key not in seen:
                seen.add(key)
                terms.append(en_name)

    for match in _ASCII_TERM_RE.findall(clean):
        candidate = match.strip()
        if len(candidate) < 3 or candidate.upper() in {"OCG", "TCG", "RAG", "LLM", "PSCT"}:
            continue
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            terms.append(candidate)

    return terms[:3]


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

        logger.info("Fetching YGOPRODeck cards with params=%s (limit=%s)", params, limit)
        response = self.session.get(self.BASE_URL, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        raw_cards = payload.get("data", [])
        if limit is not None and limit > 0:
            raw_cards = raw_cards[:limit]

        logger.info("Normalized %d cards from YGOPRODeck API", len(raw_cards))
        return [self.normalize_card(card) for card in raw_cards]

    def fetch_cards_by_ids(self, card_ids: list[int]) -> list[dict[str, Any]]:
        """Fetch cards from YGOPRODeck API by numeric Konami passcode IDs."""
        clean_ids: list[int] = []
        seen: set[int] = set()
        for raw_id in card_ids:
            try:
                cid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if cid > 0 and cid not in seen:
                seen.add(cid)
                clean_ids.append(cid)

        if not clean_ids:
            return []

        results: list[dict[str, Any]] = []
        for idx in range(0, len(clean_ids), 40):
            batch = clean_ids[idx : idx + 40]
            try:
                response = self.session.get(
                    self.BASE_URL,
                    params={"id": ",".join(str(cid) for cid in batch)},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                raw_cards = response.json().get("data", [])
                results.extend(self.normalize_card(card) for card in raw_cards)
            except Exception as exc:
                logger.warning("YGOPRODeck fetch_cards_by_ids failed for batch=%s: %s", batch[:5], exc)
        return results

    def lookup_cards_live(self, query: str, limit: int = 3) -> list[Document]:
        """On-demand YGOPRODeck card lookup returning LangChain Documents; returns [] on errors."""
        terms = _extract_live_lookup_terms(query)
        if not terms or limit <= 0:
            return []

        docs: list[Document] = []
        seen_names: set[str] = set()
        for term in terms:
            if len(docs) >= limit:
                break
            try:
                cards = self.fetch_cards(fname=term, limit=max(1, limit - len(docs)))
            except Exception as exc:
                logger.warning("YGOPRODeck live lookup failed for term=%r: %s", term, exc)
                continue

            for card in cards:
                name_en = str(card.get("name_en") or "").strip()
                if not name_en:
                    continue
                key = name_en.lower()
                if key in seen_names:
                    continue
                seen_names.add(key)

                content = (
                    f"[YGOPRODeck 실시간 카드 조회] {name_en}\n"
                    f"유형: {card.get('card_type', '')} | 종족: {card.get('race', '')} | "
                    f"속성: {card.get('attribute', '')} | 레벨/링크: {card.get('level', 0)}\n"
                    f"아키타입: {card.get('archetype', '') or '없음'} | "
                    f"금제(OCG/TCG): {card.get('ban_ocg', 'Unlimited')} / {card.get('ban_tcg', 'Unlimited')}\n"
                    f"효과: {card.get('desc', '')}"
                )
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source_type": "api_live",
                            "chunk_type": "live_card",
                            "card_name": name_en,
                            "card_name_en": name_en,
                            "card_id": int(card.get("card_id") or 0),
                            "ban_ocg": str(card.get("ban_ocg") or "Unlimited"),
                            "ban_tcg": str(card.get("ban_tcg") or "Unlimited"),
                            "image_url": str(card.get("image_url") or ""),
                            "url": "https://ygoprodeck.com/card-database/",
                        },
                    )
                )
                if len(docs) >= limit:
                    break
        return docs

    @staticmethod
    def normalize_card(raw_card: dict[str, Any]) -> dict[str, Any]:
        """Normalize a raw YGOPRODeck card payload into the project's standard schema."""
        banlist_info = raw_card.get("banlist_info") or {}
        card_images = raw_card.get("card_images") or []
        image_url = card_images[0].get("image_url", "") if card_images else ""

        return {
            "card_id": int(raw_card.get("id") or 0),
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

    @classmethod
    def merge_and_save_cards(
        cls,
        cards: list[dict[str, Any]],
        output_path: Path,
    ) -> tuple[Path, int, int]:
        """Merge newly fetched cards into `output_path` deduplicated by `name_en`."""
        existing_cards: list[dict[str, Any]] = []
        if output_path.exists():
            try:
                with output_path.open("r", encoding="utf-8") as f:
                    existing_cards = list(json.load(f).get("cards", []))
            except Exception as exc:
                logger.warning("Could not load existing cards from %s: %s", output_path, exc)

        by_en: dict[str, dict[str, Any]] = {}
        ordered: list[dict[str, Any]] = []
        for card in existing_cards:
            key = str(card.get("name_en") or "").strip().lower()
            entry = dict(card)
            ordered.append(entry)
            if key:
                by_en[key] = entry

        added = 0
        for card in cards:
            key = str(card.get("name_en") or "").strip().lower()
            if key and key in by_en:
                existing = by_en[key]
                for field in ("card_id", "image_url", "archetype", "ban_ocg", "ban_tcg", "desc"):
                    if not existing.get(field) and card.get(field):
                        existing[field] = card[field]
                continue
            entry = dict(card)
            ordered.append(entry)
            if key:
                by_en[key] = entry
            added += 1

        cls.save_cards(ordered, output_path)
        return output_path, added, len(ordered)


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
