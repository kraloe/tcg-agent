from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import requests
from langchain_core.documents import Document

from src.games.pokemon import POKEMON_KR_TO_EN_ALIASES
from src.observability.logging_config import get_logger

logger = get_logger(__name__)

_ASCII_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\"\-: ]{2,40}")
_IGNORED_ACRONYMS = {"TCG", "OCG", "PTCG", "PTCGL", "HP", "ACE", "SPEC", "EX", "RAG", "LLM"}


def _extract_pokemon_lookup_terms(query: str) -> list[str]:
    """Extract candidate English Pokémon card names from Korean aliases or ASCII phrases in `query`."""
    clean = (query or "").strip()
    if not clean:
        return []

    terms: list[str] = []
    seen: set[str] = set()
    lower = clean.lower()

    for kr_name, en_name in POKEMON_KR_TO_EN_ALIASES.items():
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


class TCGdexClient:
    """Client for fetching and normalizing Pokémon TCG cards from the free TCGdex v2 REST API."""

    BASE_URL = "https://api.tcgdex.net/v2"

    def __init__(self, timeout: int = 20, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        if hasattr(self.session, "headers") and isinstance(self.session.headers, dict):
            self.session.headers.setdefault("User-Agent", "TCG-Agent/0.4 (Multi-TCG RAG)")
            self.session.headers.setdefault("Accept", "application/json")

    def fetch_cards(
        self,
        query: str = "Charizard",
        lang: str = "en",
        limit: int | None = 30,
    ) -> list[dict[str, Any]]:
        """Search TCGdex `/v2/{lang}/cards` and fetch card details up to `limit`."""
        clean_query = (query or "").strip() or "Charizard"
        clean_lang = (lang or "en").strip().lower()
        list_url = f"{self.BASE_URL}/{clean_lang}/cards"

        logger.info("Fetching TCGdex cards with name=%r lang=%r (limit=%s)", clean_query, clean_lang, limit)
        resp = self.session.get(list_url, params={"name": clean_query}, timeout=self.timeout)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        summaries = resp.json()
        if not isinstance(summaries, list) or not summaries:
            return []

        if limit is not None and limit > 0:
            summaries = summaries[:limit]

        cards: list[dict[str, Any]] = []
        for item in summaries:
            card_id = str(item.get("id") or "").strip()
            if not card_id:
                continue
            try:
                detail_resp = self.session.get(
                    f"{self.BASE_URL}/{clean_lang}/cards/{card_id}",
                    timeout=self.timeout,
                )
                if detail_resp.status_code == 404:
                    continue
                detail_resp.raise_for_status()
                raw_card = detail_resp.json()
                cards.append(self.normalize_card(raw_card, lang=clean_lang))
            except Exception as exc:
                logger.warning("TCGdex detail fetch failed for id=%r: %s", card_id, exc)
                cards.append(self.normalize_card(item, lang=clean_lang))

        logger.info("Normalized %d Pokémon cards from TCGdex API", len(cards))
        return cards

    def lookup_cards_live(self, query: str, limit: int = 3) -> list[Document]:
        """On-demand TCGdex lookup returning LangChain Documents; returns [] on errors."""
        terms = _extract_pokemon_lookup_terms(query)
        if not terms or limit <= 0:
            return []

        docs: list[Document] = []
        seen_names: set[str] = set()
        for term in terms:
            if len(docs) >= limit:
                break
            try:
                cards = self.fetch_cards(query=term, lang="en", limit=max(1, limit - len(docs)))
            except Exception as exc:
                logger.warning("TCGdex live lookup failed for term=%r: %s", term, exc)
                continue

            for card in cards:
                display = str(card.get("name_en") or card.get("name_kr") or "").strip()
                if not display:
                    continue
                key = display.lower()
                if key in seen_names:
                    continue
                seen_names.add(key)

                subtypes_str = ", ".join(card.get("subtypes") or [])
                hp_val = int(card.get("hp") or 0)
                hp_part = f"HP {hp_val} | " if hp_val > 0 else ""
                content = (
                    f"[TCGdex 실시간 카드 조회] {display}\n"
                    f"{hp_part}구분: {card.get('supertype', '')} ({subtypes_str or '일반'}) | "
                    f"레귤레이션: {card.get('regulation_mark') or '-'}\n"
                    f"적법성 — Standard: {card.get('legal_standard', 'not_legal')} | "
                    f"Expanded: {card.get('legal_expanded', 'not_legal')}\n"
                    f"텍스트: {card.get('desc', '')}"
                )
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "game": "pokemon",
                            "source_type": "api_live",
                            "chunk_type": "live_card",
                            "card_name": display,
                            "card_name_en": str(card.get("name_en") or display),
                            "card_id": str(card.get("card_id") or ""),
                            "hp": hp_val,
                            "supertype": str(card.get("supertype") or ""),
                            "subtypes": subtypes_str,
                            "regulation_mark": str(card.get("regulation_mark") or ""),
                            "legal_standard": str(card.get("legal_standard") or "not_legal"),
                            "legal_expanded": str(card.get("legal_expanded") or "not_legal"),
                            "image_url": str(card.get("image_url") or ""),
                            "url": f"https://www.tcgdex.net/database/{card.get('card_id', '')}",
                        },
                    )
                )
                if len(docs) >= limit:
                    break
        return docs

    @staticmethod
    def normalize_card(raw_card: dict[str, Any], lang: str = "en") -> dict[str, Any]:
        """Normalize a raw TCGdex v2 card payload into the project's internal Pokémon schema."""
        raw_name = str(raw_card.get("name") or "").strip()
        is_ko = str(lang).lower().startswith("ko")

        raw_category = str(raw_card.get("category") or "Pokémon").strip()
        supertype = "Pokémon" if raw_category.lower() in ("pokemon", "pokémon") else raw_category

        subtypes: list[str] = []
        for field in ("stage", "trainerType", "energyType", "suffix"):
            val = str(raw_card.get(field) or "").strip()
            if val and val not in subtypes:
                subtypes.append(val)
        if raw_card.get("tera") and "Tera" not in subtypes:
            subtypes.append("Tera")

        text_parts: list[str] = []
        for ab in raw_card.get("abilities") or []:
            ab_name = str(ab.get("name") or "").strip()
            ab_eff = str(ab.get("effect") or "").strip()
            if ab_name or ab_eff:
                text_parts.append(f"[특성: {ab_name}] {ab_eff}".strip())
        for atk in raw_card.get("attacks") or []:
            atk_name = str(atk.get("name") or "").strip()
            atk_cost = "".join(f"{{{c}}}" for c in (atk.get("cost") or []))
            atk_dmg = str(atk.get("damage") or "").strip()
            atk_eff = str(atk.get("effect") or "").strip()
            header = f"[기술: {atk_name} {atk_cost} {atk_dmg}]".replace("  ", " ").strip()
            text_parts.append(f"{header} {atk_eff}".strip())
        if raw_card.get("effect"):
            text_parts.append(str(raw_card["effect"]).strip())

        legal = raw_card.get("legal") or {}
        legal_standard = "legal" if legal.get("standard") else "not_legal"
        legal_expanded = "legal" if legal.get("expanded") else "not_legal"

        raw_img = str(raw_card.get("image") or "").strip()
        if raw_img and not raw_img.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            image_url = f"{raw_img.rstrip('/')}/high.webp"
        else:
            image_url = raw_img

        weaknesses = raw_card.get("weaknesses") or []
        weak_str = ""
        if weaknesses and isinstance(weaknesses, list):
            w0 = weaknesses[0]
            weak_str = f"{w0.get('type', '')} {w0.get('value', '')}".strip()

        return {
            "card_id": str(raw_card.get("id") or ""),
            "name_en": "" if is_ko else raw_name,
            "name_kr": raw_name if is_ko else "",
            "supertype": supertype,
            "subtypes": subtypes,
            "hp": int(raw_card.get("hp") or 0),
            "types": list(raw_card.get("types") or []),
            "regulation_mark": str(raw_card.get("regulationMark") or "").strip(),
            "legal_standard": legal_standard,
            "legal_expanded": legal_expanded,
            "retreat_cost": int(raw_card.get("retreat") or 0),
            "weakness": weak_str,
            "desc": "\n".join(p for p in text_parts if p),
            "image_url": image_url,
        }

    @staticmethod
    def save_cards(cards: list[dict[str, Any]], output_path: Path) -> Path:
        """Persist normalized Pokémon cards as UTF-8 JSON."""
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
        """Merge newly fetched Pokémon cards into `output_path` deduplicated by card identity."""
        existing_cards: list[dict[str, Any]] = []
        if output_path.exists():
            try:
                with output_path.open("r", encoding="utf-8") as f:
                    existing_cards = list(json.load(f).get("cards", []))
            except Exception as exc:
                logger.warning("Could not load existing Pokémon cards from %s: %s", output_path, exc)

        by_key: dict[str, dict[str, Any]] = {}
        ordered: list[dict[str, Any]] = []
        for card in existing_cards:
            key = str(card.get("name_en") or card.get("name_kr") or card.get("card_id") or "").strip().lower()
            entry = dict(card)
            ordered.append(entry)
            if key:
                by_key[key] = entry

        added = 0
        for card in cards:
            key = str(card.get("name_en") or card.get("name_kr") or card.get("card_id") or "").strip().lower()
            if key and key in by_key:
                existing = by_key[key]
                for field in (
                    "card_id",
                    "image_url",
                    "hp",
                    "regulation_mark",
                    "legal_standard",
                    "legal_expanded",
                    "desc",
                ):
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
    parser = argparse.ArgumentParser(description="Fetch Pokémon TCG card data from TCGdex v2 API.")
    parser.add_argument("--query", type=str, default="Charizard", help="Card name search query.")
    parser.add_argument("--lang", choices=["en", "ko"], default="en", help="TCGdex language endpoint.")
    parser.add_argument("--limit", type=int, default=30, help="Maximum number of cards to save.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "raw" / "pokemon" / "tcgdex_cards.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    client = TCGdexClient()
    cards = client.fetch_cards(query=args.query, lang=args.lang, limit=args.limit)
    saved_path = client.save_cards(cards, args.output)
    print(f"Saved {len(cards)} Pokémon cards to {saved_path}")


if __name__ == "__main__":
    main()
