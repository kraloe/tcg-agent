from __future__ import annotations

from src.games.base import GameId, GameProfile
from src.games.mtg import MTG_PROFILE
from src.games.onepiece import ONEPIECE_PROFILE
from src.games.pokemon import POKEMON_PROFILE
from src.games.yugioh import YUGIOH_PROFILE

DEFAULT_GAME_ID: GameId = "yugioh"

GAME_REGISTRY: dict[str, GameProfile] = {
    "yugioh": YUGIOH_PROFILE,
    "mtg": MTG_PROFILE,
    "pokemon": POKEMON_PROFILE,
    "onepiece": ONEPIECE_PROFILE,
}


def get_game_profile(game_id: str | None = None) -> GameProfile:
    """Return the isolated GameProfile for `game_id`, falling back to Yu-Gi-Oh!."""
    clean = str(game_id or DEFAULT_GAME_ID).strip().lower()
    return GAME_REGISTRY.get(clean, YUGIOH_PROFILE)


def list_game_profiles() -> list[GameProfile]:
    """Return all registered game profiles in display order."""
    return [YUGIOH_PROFILE, MTG_PROFILE, POKEMON_PROFILE, ONEPIECE_PROFILE]


__all__ = [
    "DEFAULT_GAME_ID",
    "GAME_REGISTRY",
    "GameId",
    "GameProfile",
    "MTG_PROFILE",
    "ONEPIECE_PROFILE",
    "POKEMON_PROFILE",
    "YUGIOH_PROFILE",
    "get_game_profile",
    "list_game_profiles",
]
