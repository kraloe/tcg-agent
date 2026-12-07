from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_multipage_app_renders_all_pages_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception

    for page_path in (
        "app_pages/duel_tools.py",
        "app_pages/knowledge.py",
        "app_pages/benchmark.py",
        "app_pages/traces.py",
        "app_pages/chat.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception, f"Exception raised on page {page_path}: {at.exception}"


def test_switching_to_mtg_game_renders_isolated_pages_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception

    at.sidebar.segmented_control(key="sidebar_game_selector").set_value("mtg").run()
    assert not at.exception
    assert at.session_state["selected_game"] == "mtg"
    assert any("MTG" in title.value for title in at.title)

    for page_path in (
        "app_pages/duel_tools.py",
        "app_pages/knowledge.py",
        "app_pages/benchmark.py",
        "app_pages/traces.py",
        "app_pages/chat.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception, f"Exception raised in MTG mode on {page_path}: {at.exception}"


def test_switching_to_pokemon_game_renders_isolated_pages_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception

    at.sidebar.segmented_control(key="sidebar_game_selector").set_value("pokemon").run()
    assert not at.exception
    assert at.session_state["selected_game"] == "pokemon"
    assert any("포켓몬" in title.value for title in at.title)

    for page_path in (
        "app_pages/duel_tools.py",
        "app_pages/knowledge.py",
        "app_pages/benchmark.py",
        "app_pages/traces.py",
        "app_pages/chat.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception, f"Exception raised in Pokémon mode on {page_path}: {at.exception}"


def test_switching_to_onepiece_game_renders_isolated_pages_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception

    at.sidebar.segmented_control(key="sidebar_game_selector").set_value("onepiece").run()
    assert not at.exception
    assert at.session_state["selected_game"] == "onepiece"
    assert any("원피스" in title.value for title in at.title)

    for page_path in (
        "app_pages/duel_tools.py",
        "app_pages/knowledge.py",
        "app_pages/benchmark.py",
        "app_pages/traces.py",
        "app_pages/chat.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception, f"Exception raised in One Piece mode on {page_path}: {at.exception}"
