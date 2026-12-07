from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import requests
from langchain_core.documents import Document

from src.games.onepiece import ONEPIECE_KR_TO_EN_ALIASES
from src.observability.logging_config import get_logger

logger = get_logger(__name__)

_CARD_CODE_RE = re.compile(r"\b(?:OP|ST|EB|PRB)\d{2}-\d{3}\b", re.IGNORECASE)
_ASCII_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9.'\"\-: ]{2,40}")
_IGNORED_ACRONYMS = {"OPCG", "OPTCG", "TCG", "OCG", "DON", "KO", "RAG", "LLM"}


def _extract_onepiece_lookup_terms(query: str) -> list[str]:
    """Extract OPCG card codes, Korean aliases, or ASCII names from `query`."""
    clean = (query or "").strip()
    if not clean:
        return []

    terms: list[str] = []
    seen: set[str] = set()

    for code in _CARD_CODE_RE.findall(clean):
        up = code.upper()
        if up not in seen:
            seen.add(up)
            terms.append(up)

    lower = clean.lower()
    for kr_name, en_name in ONEPIECE_KR_TO_EN_ALIASES.items():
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


class OPTCGClient:
    """Client for fetching and normalizing One Piece Card Game cards from OPTCG API."""

    BASE_URL = "https://optcgapi.com/api"

    def __init__(self, timeout: int = 20, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        if hasattr(self.session, "headers") and isinstance(self.session.headers, dict):
            self.session.headers.setdefault("User-Agent", "TCG-Agent/0.5 (Multi-TCG RAG)")
            self.session.headers.setdefault("Accept", "application/json")

    def fetch_cards(
        self,
        query: str = "",
        card_id: str | None = None,
        limit: int | None = 40,
    ) -> list[dict[str, Any]]:
        """Fetch OPCG cards by exact card_id or filter `/allSetCards/` by query substring."""
        if card_id and card_id.strip():
            code = card_id.strip().upper()
            url = f"{self.BASE_URL}/sets/card/{code}/"
            logger.info("Fetching OPTCG card by code=%s", code)
            resp = self.session.get(url, timeout=self.timeout)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            payload = resp.json()
            raw_cards = payload if isinstance(payload, list) else [payload]
        else:
            url = f"{self.BASE_URL}/allSetCards/"
            logger.info("Fetching OPTCG cards with query=%r (limit=%s)", query, limit)
            resp = self.session.get(url, timeout=self.timeout)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            payload = resp.json()
            raw_cards = payload if isinstance(payload, list) else []
            clean_q = (query or "").strip().lower()
            if clean_q:
                raw_cards = [
                    c
                    for c in raw_cards
                    if clean_q
                    in " ".join(
                        str(c.get(f) or "")
                        for f in ("card_set_id", "card_name", "card_color", "sub_types", "card_text")
                    ).lower()
                ]

        if limit is not None and limit > 0:
            raw_cards = raw_cards[:limit]

        normalized = [self.normalize_card(card) for card in raw_cards if isinstance(card, dict)]
        logger.info("Normalized %d One Piece cards from OPTCG API", len(normalized))
        return normalized

    def lookup_cards_live(self, query: str, limit: int = 3) -> list[Document]:
        """On-demand OPTCG lookup returning LangChain Documents; returns [] on errors."""
        terms = _extract_onepiece_lookup_terms(query)
        if not terms or limit <= 0:
            return []

        docs: list[Document] = []
        seen_keys: set[str] = set()
        for term in terms:
            if len(docs) >= limit:
                break
            try:
                is_code = bool(_CARD_CODE_RE.fullmatch(term))
                cards = self.fetch_cards(
                    query="" if is_code else term,
                    card_id=term if is_code else None,
                    limit=max(1, limit - len(docs)),
                )
            except Exception as exc:
                logger.warning("OPTCG live lookup failed for term=%r: %s", term, exc)
                continue

            for card in cards:
                name_en = str(card.get("name_en") or "").strip()
                cid = str(card.get("card_id") or "").strip()
                key = (cid or name_en).lower()
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)

                colors_str = "/".join(card.get("colors") or []) or "Unknown"
                content = (
                    f"[OPTCG API 실시간 조회] {name_en} ({cid})\n"
                    f"유형: {card.get('card_type', '')} | 색상: {colors_str} | "
                    f"코스트: {card.get('cost', 0)} | 파워: {card.get('power', 0)} | 카운터: +{card.get('counter', 0)}\n"
                    f"특징: {card.get('traits', '') or '없음'}\n"
                    f"효과: {card.get('desc', '')}"
                )
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "game": "onepiece",
                            "source_type": "api_live",
                            "chunk_type": "live_card",
                            "card_name": name_en or cid,
                            "card_name_en": name_en,
                            "card_id": cid,
                            "card_type": str(card.get("card_type") or ""),
                            "colors": colors_str,
                            "cost": int(card.get("cost") or 0),
                            "power": int(card.get("power") or 0),
                            "counter": int(card.get("counter") or 0),
                            "ban_status": str(card.get("ban_status") or "Unlimited"),
                            "image_url": str(card.get("image_url") or ""),
                            "url": f"https://optcgapi.com/api/sets/card/{cid}/" if cid else "https://optcgapi.com/",
                        },
                    )
                )
                if len(docs) >= limit:
                    break
        return docs

    @staticmethod
    def _parse_int(value: Any, default: int = 0) -> int:
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return int(value)
        digits = re.findall(r"\d+", str(value))
        return int(digits[0]) if digits else default

    @classmethod
    def normalize_card(cls, raw_card: dict[str, Any]) -> dict[str, Any]:
        """Normalize a raw OPTCG API card payload into the project's internal One Piece schema."""
        raw_color = str(raw_card.get("card_color") or "").strip()
        colors = [part.strip() for part in re.split(r"[/,\s]+", raw_color) if part.strip()]

        return {
            "card_id": str(raw_card.get("card_set_id") or raw_card.get("card_id") or "").strip().upper(),
            "name_en": str(raw_card.get("card_name") or raw_card.get("name_en") or "").strip(),
            "name_kr": "",
            "card_type": str(raw_card.get("card_type") or "Character").strip(),
            "colors": colors,
            "cost": cls._parse_int(raw_card.get("card_cost"), 0),
            "power": cls._parse_int(raw_card.get("card_power"), 0),
            "counter": cls._parse_int(raw_card.get("counter_amount"), 0),
            "life": cls._parse_int(raw_card.get("life"), 0),
            "attribute": str(raw_card.get("attribute") or "").strip(),
            "traits": str(raw_card.get("sub_types") or raw_card.get("traits") or "").strip(),
            "trigger": str(raw_card.get("trigger") or "").strip(),
            "ban_status": "Unlimited",
            "desc": str(raw_card.get("card_text") or "").strip(),
            "image_url": str(raw_card.get("card_image") or "").strip(),
        }

    @staticmethod
    def save_cards(cards: list[dict[str, Any]], output_path: Path) -> Path:
        """Persist normalized One Piece cards as UTF-8 JSON."""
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
        """Merge newly fetched One Piece cards into `output_path` deduplicated by `card_id` or `name_en`."""
        existing_cards: list[dict[str, Any]] = []
        if output_path.exists():
            try:
                with output_path.open("r", encoding="utf-8") as f:
                    existing_cards = list(json.load(f).get("cards", []))
            except Exception as exc:
                logger.warning("Could not load existing One Piece cards from %s: %s", output_path, exc)

        by_key: dict[str, dict[str, Any]] = {}
        ordered: list[dict[str, Any]] = []
        for card in existing_cards:
            key = str(card.get("card_id") or card.get("name_en") or "").strip().lower()
            entry = dict(card)
            ordered.append(entry)
            if key:
                by_key[key] = entry

        added = 0
        for card in cards:
            key = str(card.get("card_id") or card.get("name_en") or "").strip().lower()
            if key and key in by_key:
                existing = by_key[key]
                for field in ("image_url", "traits", "desc", "attribute", "trigger"):
                    if not existing.get(field) and card.get(field):
                        existing[field] = card[field]
                continue
            entry = dict(card)
            ordered.append(entry)
            if key:
                by_key[key] = entry
            added += 1

        cls.save_cards(ordered, output_path)
        return output_path, added, len(ordered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch One Piece Card Game data from OPTCG API.")
    parser.add_argument("--query", type=str, default="", help="Filter query (name, color, trait, set).")
    parser.add_argument("--card-id", type=str, default=None, help="Specific set card ID (e.g. OP01-001).")
    parser.add_argument("--limit", type=int, default=40, help="Maximum number of cards to save.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "raw" / "onepiece" / "optcg_cards.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    client = OPTCGClient()
    cards = client.fetch_cards(query=args.query, card_id=args.card_id, limit=args.limit)
    saved_path = client.save_cards(cards, args.output)
    print(f"Saved {len(cards)} One Piece cards to {saved_path}")


if __name__ == "__main__":
    main()
