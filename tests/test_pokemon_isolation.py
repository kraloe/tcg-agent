from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.config import load_settings
from src.domain.pokemon_deck import (
    SAMPLE_POKEMON_DECKS,
    analyze_pokemon_deck,
    build_pokemon_deck_coach_prompt,
    compute_pokemon_hand_and_prize_metrics,
    parse_pokemon_decklist,
)
from src.domain.pokemon_turn import (
    POKEMON_TURN_PRESETS,
    TurnAction,
    build_pokemon_turn_ruling_prompt,
    calculate_pokemon_damage,
    simulate_pokemon_turn,
)
from src.evaluation.benchmark import load_benchmark_cases, load_report
from src.games import MTG_PROFILE, POKEMON_PROFILE, YUGIOH_PROFILE, get_game_profile, list_game_profiles
from src.graph.nodes import RouteDecision
from src.graph.workflow import build_stage3_graph
from src.ingestion.pokemon_chunker import chunk_pokemon_card, load_and_chunk_pokemon_all
from src.ingestion.tcgdex import TCGdexClient


def test_three_game_profiles_are_strictly_isolated() -> None:
    settings = load_settings()
    profiles = list_game_profiles()
    profile_ids = [p.game_id for p in profiles]
    assert {"yugioh", "mtg", "pokemon"}.issubset(set(profile_ids))

    pkmn = get_game_profile("pokemon")
    assert pkmn.resolve_raw_dir(settings).name == "pokemon"
    assert pkmn.resolve_eval_dir(settings).name == "pokemon"
    assert pkmn.resolve_collection_name(settings) == "pokemon_tcg_knowledge"

    raw_dirs = {p.resolve_raw_dir(settings) for p in profiles}
    eval_dirs = {p.resolve_eval_dir(settings) for p in profiles}
    collections = {p.resolve_collection_name(settings) for p in profiles}
    assert len(raw_dirs) == len(profiles)
    assert len(eval_dirs) == len(profiles)
    assert len(collections) == len(profiles)

    assert "사탕 진화" in POKEMON_PROFILE.slang_glossary
    assert "사탕 진화" not in YUGIOH_PROFILE.slang_glossary
    assert "사탕 진화" not in MTG_PROFILE.slang_glossary
    assert "유희왕" in POKEMON_PROFILE.router_prompt


def test_pokemon_seed_and_chunker_load_cleanly() -> None:
    settings = load_settings()
    pkmn_raw = POKEMON_PROFILE.resolve_raw_dir(settings)
    docs, stats = load_and_chunk_pokemon_all(pkmn_raw)

    assert stats["seed_cards"] >= 20
    assert stats["total_rulings"] >= 10
    assert stats["total_chunks"] > stats["seed_cards"] + stats["total_rulings"]
    assert all((d.metadata or {}).get("game") == "pokemon" for d in docs)

    sample_docs = chunk_pokemon_card(
        {
            "name_kr": "리자몽 ex",
            "name_en": "Charizard ex",
            "supertype": "Pokémon",
            "subtypes": ["Stage 2", "ex", "Tera"],
            "hp": 330,
            "types": ["Darkness"],
            "regulation_mark": "G",
            "legal_standard": "legal",
            "legal_expanded": "legal",
            "desc": "[특성: 연옥 지배] 기본 불꽃 에너지 3장 부착\n[기술: 버닝 다크 180+]",
        }
    )
    assert len(sample_docs) >= 2
    assert sample_docs[0].metadata["game"] == "pokemon"
    assert sample_docs[0].metadata["hp"] == 330


def test_tcgdex_normalize_merge_and_live_lookup(tmp_path: Path) -> None:
    raw_tcgdex = {
        "id": "sv03-125",
        "name": "Charizard ex",
        "category": "Pokemon",
        "hp": 330,
        "types": ["Darkness"],
        "stage": "Stage2",
        "suffix": "ex",
        "tera": True,
        "regulationMark": "G",
        "retreat": 2,
        "weaknesses": [{"type": "Grass", "value": "×2"}],
        "abilities": [{"name": "Infernal Reign", "effect": "Attach up to 3 Basic Fire Energy cards."}],
        "attacks": [{"name": "Burning Dark", "cost": ["Fire", "Fire"], "damage": "180+", "effect": "Does 30 more."}],
        "legal": {"standard": True, "expanded": True},
        "image": "https://assets.tcgdex.net/en/sv/sv03/125",
    }
    norm = TCGdexClient.normalize_card(raw_tcgdex, lang="en")
    assert norm["name_en"] == "Charizard ex"
    assert norm["supertype"] == "Pokémon"
    assert "Tera" in norm["subtypes"]
    assert norm["hp"] == 330
    assert norm["legal_standard"] == "legal"
    assert norm["image_url"] == "https://assets.tcgdex.net/en/sv/sv03/125/high.webp"

    out_path = tmp_path / "tcgdex.json"
    client = TCGdexClient()
    _, added1, total1 = client.merge_and_save_cards(
        [{"name_en": "Charizard ex", "legal_standard": "legal", "image_url": ""}],
        out_path,
    )
    assert (added1, total1) == (1, 1)

    _, added2, total2 = client.merge_and_save_cards(
        [
            {"name_en": "Charizard ex", "legal_standard": "legal", "image_url": "https://img/zard.webp"},
            {"name_en": "Dragapult ex", "legal_standard": "legal", "image_url": "https://img/pult.webp"},
        ],
        out_path,
    )
    assert (added2, total2) == (1, 2)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["cards"][0]["image_url"] == "https://img/zard.webp"

    list_resp = MagicMock()
    list_resp.status_code = 200
    list_resp.raise_for_status.return_value = None
    list_resp.json.return_value = [{"id": "sv03-125", "name": "Charizard ex"}]

    detail_resp = MagicMock()
    detail_resp.status_code = 200
    detail_resp.raise_for_status.return_value = None
    detail_resp.json.return_value = raw_tcgdex

    mock_session = MagicMock()
    mock_session.headers = {}
    mock_session.get.side_effect = [list_resp, detail_resp]
    live_client = TCGdexClient(session=mock_session)
    live_docs = live_client.lookup_cards_live("리자몽 ex 특성 알려줘", limit=2)
    assert len(live_docs) == 1
    assert live_docs[0].metadata["game"] == "pokemon"
    assert live_docs[0].metadata["source_type"] == "api_live"
    assert live_docs[0].metadata["card_name_en"] == "Charizard ex"


def test_pokemon_deck_analyzer_60_cards_and_ace_spec() -> None:
    settings = load_settings()
    raw_dir = POKEMON_PROFILE.resolve_raw_dir(settings)
    seed = json.loads((raw_dir / "kr_seed_cards_rulings.json").read_text(encoding="utf-8"))
    catalog = seed["cards"]

    parsed = parse_pokemon_decklist("Pokémon: 4\n4 Charmander OBF 26\nEnergy: 10\n10 Basic {R} Energy SVE 2")
    assert parsed == [("Charmander", 4), ("Basic Fire Energy", 10)]

    std_analysis = analyze_pokemon_deck(SAMPLE_POKEMON_DECKS["Standard"], catalog, deck_format="Standard")
    assert std_analysis.total_count == 60
    assert std_analysis.basic_pokemon_count == 9
    assert std_analysis.ace_spec_count == 1
    assert not std_analysis.legality_violations
    assert not std_analysis.size_warnings
    assert "포켓몬 TCG Standard" in build_pokemon_deck_coach_prompt(std_analysis)

    bad_deck = analyze_pokemon_deck(
        "2 Prime Catcher\n5 Nest Ball\n10 Basic Fire Energy",
        catalog,
        deck_format="Standard",
    )
    assert any("ACE SPEC" in v for v in bad_deck.legality_violations)
    assert any("4장 제한" in v for v in bad_deck.legality_violations)
    assert len(bad_deck.size_warnings) == 2  # not 60 cards + 0 basic pokemon

    o7, prizes = compute_pokemon_hand_and_prize_metrics(60, 12, 11, 8, 10)
    assert abs(o7["mulligan_rate"] + o7["basic_1plus"] - 1.0) < 0.001
    assert 0.09 < prizes["copy_1_prized"] < 0.11  # 6/60 = 10%


def test_pokemon_turn_simulator_and_damage_calc() -> None:
    ok_preset = POKEMON_TURN_PRESETS["리자몽 ex 2턴 사탕 진화 & 연옥 지배"]
    ok_actions = [TurnAction(position=idx, **item) for idx, item in enumerate(ok_preset["actions"], start=1)]
    sim_ok = simulate_pokemon_turn(ok_actions, is_turn1_going_first=ok_preset["is_turn1_going_first"])
    assert sim_ok.is_valid
    assert "flowchart TD" in sim_ok.mermaid_diagram
    assert "포켓몬 카드 게임" in build_pokemon_turn_ruling_prompt(sim_ok)

    bad_preset = POKEMON_TURN_PRESETS["선공 1턴 불법 서포트·진화·공격 테스트"]
    bad_actions = [TurnAction(position=idx, **item) for idx, item in enumerate(bad_preset["actions"], start=1)]
    sim_bad = simulate_pokemon_turn(bad_actions, is_turn1_going_first=bad_preset["is_turn1_going_first"])
    assert not sim_bad.is_valid
    assert len(sim_bad.errors) == 3

    # Active weakness + resistance
    res_active = calculate_pokemon_damage(180, apply_weakness=True, apply_resistance=True, flat_bonus=30)
    assert res_active["final_damage"] == (180 + 30) * 2 - 30  # 390

    # Tera bench damage immunity vs damage counters
    res_tera_dmg = calculate_pokemon_damage(120, is_bench_target=True, target_is_tera=True, is_damage_counters=False)
    assert res_tera_dmg["final_damage"] == 0
    assert res_tera_dmg["blocked_by_tera"] is True

    res_tera_cnt = calculate_pokemon_damage(60, is_bench_target=True, target_is_tera=True, is_damage_counters=True)
    assert res_tera_cnt["final_damage"] == 60
    assert res_tera_cnt["counters"] == 6
    assert res_tera_cnt["blocked_by_tera"] is False


def test_stage3_graph_with_pokemon_profile_blocks_yugioh_ood() -> None:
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
        [RouteDecision(route="out_of_domain", reason="유희왕 카드 질의는 포켓몬 TCG 도메인 외입니다.", search_query="")]
    )
    graph = build_stage3_graph(
        retriever_fn=lambda _q, _f=None: [Document(page_content="should not run")],
        web_search_fn=lambda _q: [],
        llm=mock_llm,
        game_profile=POKEMON_PROFILE,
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
    assert "포켓몬 TCG" in out["generation"]
    assert "포켓몬" in mock_llm.seen_system_prompts[0]


def test_pokemon_benchmark_cases_and_sample_report_valid() -> None:
    settings = load_settings()
    pkmn_eval_dir = POKEMON_PROFILE.resolve_eval_dir(settings)
    cases = load_benchmark_cases(pkmn_eval_dir / "benchmark_questions.json")
    assert len(cases) == 12
    assert {c.category for c in cases} == {"slang_rewrite", "ruling_exact", "live_meta", "out_of_domain"}

    report = load_report(pkmn_eval_dir / "sample_report.json")
    assert report is not None
    assert set(report["summaries"].keys()) == {"1", "2", "3"}
