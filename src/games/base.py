from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.config import Settings

GameId = Literal["yugioh", "mtg", "pokemon", "onepiece"]


@dataclass(frozen=True)
class GameProfile:
    """Isolated configuration, prompts, glossaries, and UI metadata for a single TCG."""

    game_id: GameId
    display_name: str
    short_label: str
    icon: str
    subtitle: str
    chat_placeholder: str
    live_api_name: str
    live_api_label: str
    live_api_help: str
    collection_name: str
    raw_subdir: str
    eval_subdir: str
    system_prompt: str
    router_prompt: str
    grader_prompt: str
    judge_prompt: str
    rewrite_role_desc: str
    rewrite_rules_hint: str
    fallback_game_label: str
    fallback_hint_examples: str
    fallback_collect_hint: str
    slang_glossary: dict[str, str] = field(default_factory=dict)
    card_aliases: dict[str, str] = field(default_factory=dict)
    starter_suggestions: dict[str, str] = field(default_factory=dict)
    demo_scenarios: dict[str, dict[str, Any]] = field(default_factory=dict)

    def resolve_raw_dir(self, settings: Settings) -> Path:
        """Return the isolated raw data directory for this game."""
        if not self.raw_subdir:
            return settings.raw_data_dir
        return settings.raw_data_dir / self.raw_subdir

    def resolve_eval_dir(self, settings: Settings) -> Path:
        """Return the isolated evaluation directory for this game."""
        if not self.eval_subdir:
            return settings.eval_dir
        return settings.eval_dir / self.eval_subdir

    def resolve_collection_name(self, settings: Settings) -> str:
        """Return the isolated ChromaDB collection name for this game."""
        if self.game_id == "yugioh":
            return settings.collection_name
        return self.collection_name

    def merge_glossary(self, custom_terms: dict[str, str] | None = None) -> dict[str, str]:
        """Merge the base slang glossary for this game with optional user-supplied entries."""
        merged = dict(self.slang_glossary)
        if custom_terms:
            for key, value in custom_terms.items():
                clean_key = str(key or "").strip()
                clean_val = str(value or "").strip()
                if clean_key and clean_val:
                    merged[clean_key] = clean_val
        return merged

    def format_glossary_for_prompt(self, custom_terms: dict[str, str] | None = None) -> str:
        """Format the game's slang-to-official-term glossary for the Rewrite prompt."""
        glossary = self.merge_glossary(custom_terms)
        return "\n".join(f"- `{slang}` → {official}" for slang, official in glossary.items())

    def format_cross_lingual_hints(self) -> str:
        """Format Korean-to-English card name aliases for cross-lingual retrieval."""
        return "\n".join(f"- `{kr}` → `{en}`" for kr, en in self.card_aliases.items())

    def preview_glossary_expansion(
        self,
        text: str,
        custom_terms: dict[str, str] | None = None,
    ) -> list[tuple[str, str]]:
        """Return `(matched_term, expansion)` pairs found in `text` across slang and KR->EN aliases."""
        clean = (text or "").strip()
        if not clean:
            return []
        lower = clean.lower()
        matches: list[tuple[str, str]] = []
        seen: set[str] = set()

        for slang, official in self.merge_glossary(custom_terms).items():
            if slang.lower() in lower and slang not in seen:
                seen.add(slang)
                matches.append((slang, official))

        for kr_name, en_name in self.card_aliases.items():
            if kr_name.lower() in lower and kr_name not in seen:
                seen.add(kr_name)
                matches.append((kr_name, en_name))

        return matches

    def build_rewrite_system_prompt(self, extra_glossary: dict[str, str] | None = None) -> str:
        """Construct the game-specific Query Rewriter system prompt."""
        return f"""{self.rewrite_role_desc}

[{self.short_label} 은어 → 공식 용어 변환 사전]
{self.format_glossary_for_prompt(extra_glossary)}

[한글 카드명 → 영문 공식 카드명 참고 (영문 API·색인 매칭용)]
{self.format_cross_lingual_hints()}

규칙:
1. 이전 검색 질의와 완전히 동일한 문장을 반복하지 마세요.
2. {self.rewrite_rules_hint}
3. 특정 카드가 언급된 경우 한국어 공식명과 영문 공식 카드명을 함께 병기해 한·영 색인 모두에서 검색되게 하세요.
4. 불필요한 감탄사나 질문 어미 대신 검색에 유리한 핵심 키워드 구문으로 간결하게 작성하세요.
"""
