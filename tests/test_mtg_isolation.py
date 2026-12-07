from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.config import load_settings
from src.domain.mtg_deck import (
    SAMPLE_MTG_DECKS,
    analyze_mtg_deck,
    build_mtg_deck_coach_prompt,
    compute_mtg_opening_hand_metrics,
    parse_mtg_decklist,
)
from src.domain.mtg_stack import (
    MTG_STACK_PRESETS,
    StackItem,
    build_mtg_stack_ruling_prompt,
    infer_mtg_speed,
    simulate_mtg_stack,
)
from src.evaluation.benchmark import load_benchmark_cases, load_report
from src.games import MTG_PROFILE, YUGIOH_PROFILE, get_game_profile, list_game_profiles
from src.graph.nodes import GradeDecision, RouteDecision
from src.graph.workflow import build_stage3_graph
from src.ingestion.mtg_chunker import chunk_mtg_card, load_and_chunk_mtg_all
from src.ingestion.scryfall import ScryfallClient


def test_game_profiles_are_strictly_isolated() -> None:
    settings = load_settings()
    ygo = get_game_profile("yugioh")
    mtg = get_game_profile("mtg")

    assert ygo.game_id == "yugioh"
    assert mtg.game_id == "mtg"
    assert len(list_game_profiles()) >= 2

    assert ygo.resolve_raw_dir(settings) != mtg.resolve_raw_dir(settings)
    assert ygo.resolve_eval_dir(settings) != mtg.resolve_eval_dir(settings)
    assert ygo.resolve_collection_name(settings) != mtg.resolve_collection_name(settings)
    assert mtg.resolve_raw_dir(settings).name == "mtg"
    assert mtg.resolve_eval_dir(settings).name == "mtg"
    assert mtg.resolve_collection_name(settings) == "mtg_tcg_knowledge"

    assert "패트랩" in YUGIOH_PROFILE.slang_glossary
    assert "패트랩" not in MTG_PROFILE.slang_glossary
    assert "스택" in MTG_PROFILE.slang_glossary
    assert "리애니" in MTG_PROFILE.slang_glossary
    assert "Magic: The Gathering" in MTG_PROFILE.system_prompt
    assert "유희왕" in MTG_PROFILE.router_prompt  # listed under out_of_domain


def test_mtg_seed_and_chunker_load_cleanly() -> None:
    settings = load_settings()
    mtg_raw = MTG_PROFILE.resolve_raw_dir(settings)
    docs, stats = load_and_chunk_mtg_all(mtg_raw)

    assert stats["seed_cards"] >= 20
    assert stats["total_rulings"] >= 10
    assert stats["total_chunks"] > stats["seed_cards"] + stats["total_rulings"]
    assert all((d.metadata or {}).get("game") == "mtg" for d in docs)

    sample_docs = chunk_mtg_card(
        {
            "name_kr": "번개",
            "name_en": "Lightning Bolt",
            "mana_cost": "{R}",
            "cmc": 1.0,
            "colors": ["R"],
            "color_identity": ["R"],
            "card_type": "Instant",
            "legal_standard": "not_legal",
            "legal_modern": "legal",
            "legal_commander": "legal",
            "desc": "Lightning Bolt deals 3 damage to any target.",
        }
    )
    assert len(sample_docs) >= 2
    assert sample_docs[0].metadata["game"] == "mtg"
    assert sample_docs[0].metadata["mana_cost"] == "{R}"


def test_scryfall_normalize_merge_and_live_lookup(tmp_path: Path) -> None:
    dfc_payload = {
        "id": "dfc-1",
        "name": "Fable of the Mirror-Breaker // Reflection of Kiki-Jiki",
        "type_line": "Enchantment — Saga // Enchantment Creature — Goblin Shaman",
        "cmc": 3.0,
        "color_identity": ["R"],
        "legalities": {"standard": "not_legal", "modern": "legal", "commander": "legal"},
        "card_faces": [
            {
                "mana_cost": "{2}{R}",
                "oracle_text": "Create a 2/2 red Goblin Shaman token.",
                "colors": ["R"],
                "image_uris": {"normal": "https://cards.scryfall.io/normal/front.jpg"},
            },
            {
                "mana_cost": "",
                "oracle_text": "{1}, {T}: Create a token copy.",
                "colors": ["R"],
            },
        ],
    }
    norm = ScryfallClient.normalize_card(dfc_payload)
    assert norm["mana_cost"] == "{2}{R}"
    assert norm["image_url"] == "https://cards.scryfall.io/normal/front.jpg"
    assert norm["legal_modern"] == "legal"
    assert "Goblin Shaman" in norm["desc"]

    out_path = tmp_path / "scryfall.json"
    client = ScryfallClient()
    _, added1, total1 = client.merge_and_save_cards(
        [{"name_en": "Lightning Bolt", "legal_modern": "legal", "image_url": ""}],
        out_path,
    )
    assert (added1, total1) == (1, 1)

    _, added2, total2 = client.merge_and_save_cards(
        [
            {"name_en": "Lightning Bolt", "legal_modern": "legal", "image_url": "https://img/bolt.jpg"},
            {"name_en": "Counterspell", "legal_modern": "legal", "image_url": "https://img/cs.jpg"},
        ],
        out_path,
    )
    assert (added2, total2) == (1, 2)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["cards"][0]["image_url"] == "https://img/bolt.jpg"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "has_more": False,
        "data": [
            {
                "id": "bolt-id",
                "name": "Lightning Bolt",
                "mana_cost": "{R}",
                "cmc": 1.0,
                "type_line": "Instant",
                "oracle_text": "Lightning Bolt deals 3 damage to any target.",
                "colors": ["R"],
                "color_identity": ["R"],
                "legalities": {"standard": "not_legal", "modern": "legal", "commander": "legal"},
                "image_uris": {"normal": "https://cards.scryfall.io/normal/bolt.jpg"},
                "scryfall_uri": "https://scryfall.com/card/bolt",
            }
        ],
    }
    mock_session = MagicMock()
    mock_session.headers = {}
    mock_session.get.return_value = mock_resp
    live_client = ScryfallClient(session=mock_session)
    live_docs = live_client.lookup_cards_live("번개 효과 알려줘", limit=2)
    assert len(live_docs) == 1
    assert live_docs[0].metadata["game"] == "mtg"
    assert live_docs[0].metadata["source_type"] == "api_live"
    assert live_docs[0].metadata["card_name_en"] == "Lightning Bolt"


def test_mtg_deck_analyzer_modern_and_commander() -> None:
    settings = load_settings()
    raw_dir = MTG_PROFILE.resolve_raw_dir(settings)
    seed = json.loads((raw_dir / "kr_seed_cards_rulings.json").read_text(encoding="utf-8"))
    catalog = seed["cards"]

    parsed = parse_mtg_decklist("Deck\n4 Lightning Bolt (2X2) 117\nSideboard\n2 Fatal Push")
    assert parsed["main"] == [("Lightning Bolt", 4)]
    assert parsed["sideboard"] == [("Fatal Push", 2)]

    modern_analysis = analyze_mtg_deck(SAMPLE_MTG_DECKS["Modern"], catalog, deck_format="Modern")
    assert modern_analysis.main_count == 60
    assert modern_analysis.land_count == 24
    assert not modern_analysis.legality_violations
    assert not modern_analysis.size_warnings
    assert sum(modern_analysis.mana_curve.values()) == 36
    assert "MTG Modern" in build_mtg_deck_coach_prompt(modern_analysis)

    cmd_analysis = analyze_mtg_deck(SAMPLE_MTG_DECKS["Commander"], catalog, deck_format="Commander")
    assert cmd_analysis.commander_count == 1
    assert cmd_analysis.main_count + cmd_analysis.commander_count == 100
    assert not cmd_analysis.legality_violations

    illegal_cmd = analyze_mtg_deck(
        "Commander\n1 Sheoldred, the Apocalypse\nDeck\n1 Lightning Bolt\n2 Counterspell\n97 Swamp",
        catalog,
        deck_format="Commander",
    )
    assert illegal_cmd.legality_violations  # color identity + singleton copy limit violations

    odds = compute_mtg_opening_hand_metrics(60, 24, 16, 12, hand_size=7)
    assert abs(odds["lands_2_to_4"] + odds["land_screw_0_1"] + odds["land_flood_5plus"] - 1.0) < 0.01


def test_mtg_stack_simulator_validation_and_lifo() -> None:
    assert infer_mtg_speed("Instant", "") == "Instant / Flash"
    assert infer_mtg_speed("Sorcery", "") == "Sorcery Speed"

    valid_items = [StackItem(position=idx, **item) for idx, item in enumerate(MTG_STACK_PRESETS["번개 → 주문 무효화 → 강제 의지"], start=1)]
    sim_ok = simulate_mtg_stack(valid_items)
    assert sim_ok.is_valid
    assert sim_ok.resolution_steps[0]["card_name"].startswith("Force of Will")
    assert "flowchart TD" in sim_ok.mermaid_diagram
    assert "LIFO" in build_mtg_stack_ruling_prompt(sim_ok)

    illegal_items = [
        StackItem(position=idx, **item)
        for idx, item in enumerate(MTG_STACK_PRESETS["집중마법 불법 스택 테스트"], start=1)
    ]
    sim_bad = simulate_mtg_stack(illegal_items)
    assert not sim_bad.is_valid
    assert len(sim_bad.errors) == 1


def test_stage3_graph_with_mtg_profile_blocks_yugioh_ood() -> None:
    @dataclass
    class _FakeResp:
        content: str

    class _MockLLM:
        def __init__(self, responses: list[Any]) -> None:
            self._queue = list(responses)
            self.seen_system_prompts: list[str] = []

        def with_structured_output(self, _schema: type) -> _MockLLM:
            return self

        def invoke(self, messages: list) -> Any:
            if messages:
                self.seen_system_prompts.append(str(messages[0].content))
            if self._queue:
                return self._queue.pop(0)
            return _FakeResp(content="### 1. 한줄 시너지 요약\n- OK")

    mock_llm = _MockLLM(
        [RouteDecision(route="out_of_domain", reason="유희왕 카드 질의는 MTG 도메인 외입니다.", search_query="")]
    )
    graph = build_stage3_graph(
        retriever_fn=lambda _q, _f=None: [Document(page_content="should not run")],
        web_search_fn=lambda _q: [],
        llm=mock_llm,
        game_profile=MTG_PROFILE,
    )
    out = graph.invoke(
        {
            "question": "하루 우라라 효과 알려줘",
            "original_question": "하루 우라라 효과 알려줘",
            "documents": [],
            "retry_count": 0,
            "max_retries": 2,
            "generation": "",
            "filters": {},
            "steps": [],
        }
    )
    assert out["insufficient_evidence"] is True
    assert "Magic: The Gathering" in out["generation"]
    assert "Magic: The Gathering" in mock_llm.seen_system_prompts[0]


def test_mtg_benchmark_cases_and_sample_report_valid() -> None:
    settings = load_settings()
    mtg_eval_dir = MTG_PROFILE.resolve_eval_dir(settings)
    cases = load_benchmark_cases(mtg_eval_dir / "benchmark_questions.json")
    assert len(cases) == 12
    assert {c.category for c in cases} == {"slang_rewrite", "ruling_exact", "live_meta", "out_of_domain"}

    report = load_report(mtg_eval_dir / "sample_report.json")
    assert report is not None
    assert set(report["summaries"].keys()) == {"1", "2", "3"}
