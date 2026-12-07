from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import requests
from langchain_core.documents import Document

from src.games.mtg import MTG_KR_TO_EN_ALIASES
from src.observability.logging_config import get_logger

logger = get_logger(__name__)

_ASCII_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\",\-: ]{2,40}")
_IGNORED_ACRONYMS = {"MTG", "EDH", "CEDH", "CMC", "SBA", "LIFO", "APNAP", "RAG", "LLM", "TCG", "OCG"}


def _extract_mtg_lookup_terms(query: str) -> list[str]:
    """Extract candidate English MTG card names from Korean aliases or ASCII phrases in `query`."""
    clean = (query or "").strip()
    if not clean:
        return []

    terms: list[str] = []
    seen: set[str] = set()
    lower = clean.lower()

    for kr_name, en_name in MTG_KR_TO_EN_ALIASES.items():
        if kr_name.lower() in lower:
            key = en_name.lower()
            if key not in seen:
                seen.add(key)
                terms.append(en_name)

    for match in _ASCII_TERM_RE.findall(clean):
        candidate = match.strip()
        if len(candidate) < 3 or candidate.upper() in _IGNORED_ACRONYMS:
            continue
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            terms.append(candidate)

    return terms[:3]


class ScryfallClient:
    """Client for fetching and normalizing Magic: The Gathering cards & rulings from Scryfall API."""

    BASE_URL = "https://api.scryfall.com"

    def __init__(self, timeout: int = 20, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        if hasattr(self.session, "headers") and isinstance(self.session.headers, dict):
            self.session.headers.setdefault("User-Agent", "TCG-Agent/0.3 (Multi-TCG RAG)")
            self.session.headers.setdefault("Accept", "application/json")

    def fetch_cards(
        self,
        query: str = "f:modern OR f:commander",
        order: str = "edhrec",
        limit: int | None = 40,
    ) -> list[dict[str, Any]]:
        """Fetch MTG cards via Scryfall `/cards/search` and normalize into internal MTG schema."""
        clean_query = (query or "").strip() or "f:modern OR f:commander"
        params: dict[str, str] = {"q": clean_query}
        if order:
            params["order"] = order

        logger.info("Fetching Scryfall cards with query=%r order=%r (limit=%s)", clean_query, order, limit)
        raw_cards: list[dict[str, Any]] = []
        next_url: str | None = f"{self.BASE_URL}/cards/search"
        next_params: dict[str, str] | None = params

        while next_url:
            response = self.session.get(next_url, params=next_params, timeout=self.timeout)
            if response.status_code == 404:
                return []
            response.raise_for_status()
            payload = response.json()
            batch = payload.get("data", [])
            raw_cards.extend(batch)
            if limit is not None and limit > 0 and len(raw_cards) >= limit:
                raw_cards = raw_cards[:limit]
                break
            if payload.get("has_more") and payload.get("next_page"):
                next_url = str(payload["next_page"])
                next_params = None
            else:
                next_url = None

        logger.info("Normalized %d MTG cards from Scryfall API", len(raw_cards))
        return [self.normalize_card(card) for card in raw_cards]

    def fetch_card_rulings(self, scryfall_id: str) -> list[dict[str, Any]]:
        """Fetch official Scryfall rulings for a specific card UUID."""
        clean_id = (scryfall_id or "").strip()
        if not clean_id:
            return []
        try:
            response = self.session.get(
                f"{self.BASE_URL}/cards/{clean_id}/rulings",
                timeout=self.timeout,
            )
            if response.status_code == 404:
                return []
            response.raise_for_status()
            return [
                {
                    "source": str(item.get("source") or "wotc"),
                    "published_at": str(item.get("published_at") or ""),
                    "comment": str(item.get("comment") or "").strip(),
                }
                for item in response.json().get("data", [])
                if str(item.get("comment") or "").strip()
            ]
        except Exception as exc:
            logger.warning("Scryfall fetch_card_rulings failed for id=%s: %s", clean_id, exc)
            return []

    def lookup_cards_live(self, query: str, limit: int = 3) -> list[Document]:
        """On-demand Scryfall card lookup returning LangChain Documents; returns [] on errors."""
        terms = _extract_mtg_lookup_terms(query)
        if not terms or limit <= 0:
            return []

        docs: list[Document] = []
        seen_names: set[str] = set()
        for term in terms:
            if len(docs) >= limit:
                break
            try:
                cards = self.fetch_cards(query=term, order="edhrec", limit=max(1, limit - len(docs)))
            except Exception as exc:
                logger.warning("Scryfall live lookup failed for term=%r: %s", term, exc)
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
                    f"[Scryfall 실시간 카드 조회] {name_en}\n"
                    f"마나 비용: {card.get('mana_cost', '') or '없음'} (CMC {card.get('cmc', 0)}) | "
                    f"유형: {card.get('card_type', '')}\n"
                    f"포맷 적법성 — Standard: {card.get('legal_standard', 'not_legal')} | "
                    f"Modern: {card.get('legal_modern', 'not_legal')} | "
                    f"Commander: {card.get('legal_commander', 'not_legal')}\n"
                    f"오라클 텍스트: {card.get('desc', '')}"
                )
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "game": "mtg",
                            "source_type": "api_live",
                            "chunk_type": "live_card",
                            "card_name": name_en,
                            "card_name_en": name_en,
                            "card_id": str(card.get("card_id") or ""),
                            "mana_cost": str(card.get("mana_cost") or ""),
                            "cmc": float(card.get("cmc") or 0.0),
                            "legal_standard": str(card.get("legal_standard") or "not_legal"),
                            "legal_modern": str(card.get("legal_modern") or "not_legal"),
                            "legal_commander": str(card.get("legal_commander") or "not_legal"),
                            "image_url": str(card.get("image_url") or ""),
                            "url": str(card.get("scryfall_uri") or "https://scryfall.com/"),
                        },
                    )
                )
                if len(docs) >= limit:
                    break
        return docs

    @staticmethod
    def normalize_card(raw_card: dict[str, Any]) -> dict[str, Any]:
        """Normalize a raw Scryfall card payload (single-faced or double-faced) into internal schema."""
        faces = raw_card.get("card_faces") or []
        image_uris = raw_card.get("image_uris") or {}
        if not image_uris and faces:
            image_uris = faces[0].get("image_uris") or {}
        image_url = image_uris.get("normal") or image_uris.get("large") or image_uris.get("small") or ""

        mana_cost = str(raw_card.get("mana_cost") or "").strip()
        if not mana_cost and faces:
            mana_cost = " // ".join(
                str(face.get("mana_cost") or "").strip() for face in faces if face.get("mana_cost")
            )

        desc = str(raw_card.get("oracle_text") or "").strip()
        if not desc and faces:
            desc = "\n//\n".join(
                str(face.get("oracle_text") or "").strip() for face in faces if face.get("oracle_text")
            )

        colors = raw_card.get("colors")
        if colors is None and faces:
            merged_colors: list[str] = []
            for face in faces:
                for col in face.get("colors") or []:
                    if col not in merged_colors:
                        merged_colors.append(col)
            colors = merged_colors

        legalities = raw_card.get("legalities") or {}

        return {
            "card_id": str(raw_card.get("id") or ""),
            "name_en": str(raw_card.get("name", "")).strip(),
            "name_kr": str(raw_card.get("printed_name", "") or "").strip(),
            "mana_cost": mana_cost,
            "cmc": float(raw_card.get("cmc") or 0.0),
            "colors": list(colors or []),
            "color_identity": list(raw_card.get("color_identity") or []),
            "card_type": str(raw_card.get("type_line", "")).strip(),
            "power": str(raw_card.get("power", "") or "").strip(),
            "toughness": str(raw_card.get("toughness", "") or "").strip(),
            "keywords": list(raw_card.get("keywords") or []),
            "legal_standard": str(legalities.get("standard", "not_legal") or "not_legal").strip(),
            "legal_modern": str(legalities.get("modern", "not_legal") or "not_legal").strip(),
            "legal_commander": str(legalities.get("commander", "not_legal") or "not_legal").strip(),
            "desc": desc,
            "image_url": str(image_url).strip(),
            "scryfall_uri": str(raw_card.get("scryfall_uri") or "").strip(),
        }

    @staticmethod
    def save_cards(cards: list[dict[str, Any]], output_path: Path) -> Path:
        """Persist normalized MTG cards as UTF-8 JSON."""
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
        """Merge newly fetched MTG cards into `output_path` deduplicated by `name_en`."""
        existing_cards: list[dict[str, Any]] = []
        if output_path.exists():
            try:
                with output_path.open("r", encoding="utf-8") as f:
                    existing_cards = list(json.load(f).get("cards", []))
            except Exception as exc:
                logger.warning("Could not load existing MTG cards from %s: %s", output_path, exc)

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
                for field in (
                    "card_id",
                    "image_url",
                    "mana_cost",
                    "legal_standard",
                    "legal_modern",
                    "legal_commander",
                    "desc",
                    "scryfall_uri",
                ):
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
    parser = argparse.ArgumentParser(description="Fetch MTG card data from Scryfall API.")
    parser.add_argument(
        "--query",
        type=str,
        default="f:modern OR f:commander",
        help="Scryfall search query syntax.",
    )
    parser.add_argument("--order", type=str, default="edhrec", help="Scryfall sort order.")
    parser.add_argument("--limit", type=int, default=40, help="Maximum number of cards to save.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "raw" / "mtg" / "scryfall_cards.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    client = ScryfallClient()
    cards = client.fetch_cards(query=args.query, order=args.order, limit=args.limit)
    saved_path = client.save_cards(cards, args.output)
    print(f"Saved {len(cards)} MTG cards to {saved_path}")


if __name__ == "__main__":
    main()
