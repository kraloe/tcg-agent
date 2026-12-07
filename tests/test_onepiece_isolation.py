from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.config import load_settings
from src.domain.onepiece_battle import (
    ONEPIECE_BATTLE_PRESETS,
    build_onepiece_battle_ruling_prompt,
    get_don_turn_schedule,
    simulate_onepiece_battle,
)
from src.domain.onepiece_deck import (
    SAMPLE_ONEPIECE_DECKS,
    analyze_onepiece_deck,
    build_onepiece_deck_coach_prompt,
    compute_onepiece_opening_hand_metrics,
    parse_onepiece_decklist,
)
from src.evaluation.benchmark import load_benchmark_cases, load_report
from src.games import (
    MTG_PROFILE,
    ONEPIECE_PROFILE,
    POKEMON_PROFILE,
    YUGIOH_PROFILE,
    get_game_profile,
    list_game_profiles,
)
from src.graph.nodes import RouteDecision
from src.graph.workflow import build_stage3_graph
from src.ingestion.onepiece_chunker import chunk_onepiece_card, load_and_chunk_onepiece_all
from src.ingestion.optcg import OPTCGClient


def test_four_game_profiles_are_strictly_isolated() -> None:
    settings = load_settings()
    profiles = list_game_profiles()
    assert [p.game_id for p in profiles] == ["yugioh", "mtg", "pokemon", "onepiece"]

    op = get_game_profile("onepiece")
    assert op.resolve_raw_dir(settings).name == "onepiece"
    assert op.resolve_eval_dir(settings).name == "onepiece"
    assert op.resolve_collection_name(settings) == "onepiece_tcg_knowledge"

    assert len({p.resolve_raw_dir(settings) for p in profiles}) == 4
    assert len({p.resolve_eval_dir(settings) for p in profiles}) == 4
    assert len({p.resolve_collection_name(settings) for p in profiles}) == 4

    assert "2000카운터" in ONEPIECE_PROFILE.slang_glossary
    assert "2000카운터" not in YUGIOH_PROFILE.slang_glossary
    assert "2000카운터" not in MTG_PROFILE.slang_glossary
    assert "2000카운터" not in POKEMON_PROFILE.slang_glossary
    assert "유희왕" in ONEPIECE_PROFILE.router_prompt


def test_onepiece_seed_and_chunker_load_cleanly() -> None:
    settings = load_settings()
    op_raw = ONEPIECE_PROFILE.resolve_raw_dir(settings)
    docs, stats = load_and_chunk_onepiece_all(op_raw)

    assert stats["seed_cards"] >= 20
    assert stats["total_rulings"] >= 10
    assert stats["total_chunks"] > stats["seed_cards"] + stats["total_rulings"]
    assert all((d.metadata or {}).get("game") == "onepiece" for d in docs)

    sample_docs = chunk_onepiece_card(
        {
            "card_id": "OP01-025",
            "name_kr": "롤로노아 조로",
            "name_en": "Roronoa Zoro",
            "card_type": "Character",
            "colors": ["Red"],
            "cost": 3,
            "power": 5000,
            "counter": 0,
            "desc": "[속공] (이 카드는 등장한 턴에 어택할 수 있다.)",
        }
    )
    assert len(sample_docs) >= 2
    assert sample_docs[0].metadata["game"] == "onepiece"
    assert sample_docs[0].metadata["card_id"] == "OP01-025"


def test_optcg_normalize_merge_and_live_lookup(tmp_path: Path) -> None:
    raw_card = {
        "card_set_id": "OP01-025",
        "card_name": "Roronoa Zoro",
        "card_type": "Character",
        "card_color": "Red",
        "card_cost": "3",
        "card_power": "5000",
        "counter_amount": "0",
        "attribute": "Slash",
        "sub_types": "Supernovas/Straw Hat Crew",
        "card_text": "[Rush] (This card can attack on the turn in which it is played.)",
        "card_image": "https://optcgapi.com/media/static/Card_Images/OP01-025.jpg",
    }
    norm = OPTCGClient.normalize_card(raw_card)
    assert norm["card_id"] == "OP01-025"
    assert norm["colors"] == ["Red"]
    assert norm["cost"] == 3
    assert norm["power"] == 5000
    assert norm["counter"] == 0

    out_path = tmp_path / "optcg.json"
    client = OPTCGClient()
    _, added1, total1 = client.merge_and_save_cards(
        [{"card_id": "OP01-025", "name_en": "Roronoa Zoro", "image_url": ""}],
        out_path,
    )
    assert (added1, total1) == (1, 1)

    _, added2, total2 = client.merge_and_save_cards(
        [
            {"card_id": "OP01-025", "name_en": "Roronoa Zoro", "image_url": "https://img/zoro.jpg"},
            {"card_id": "OP01-006", "name_en": "Otama", "image_url": "https://img/otama.jpg"},
        ],
        out_path,
    )
    assert (added2, total2) == (1, 2)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["cards"][0]["image_url"] == "https://img/zoro.jpg"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = [raw_card]

    mock_session = MagicMock()
    mock_session.headers = {}
    mock_session.get.return_value = mock_resp
    live_client = OPTCGClient(session=mock_session)
    live_docs = live_client.lookup_cards_live("OP01-025 효과 알려줘", limit=2)
    assert len(live_docs) == 1
    assert live_docs[0].metadata["game"] == "onepiece"
    assert live_docs[0].metadata["card_id"] == "OP01-025"


def test_onepiece_deck_analyzer_50_cards_color_and_banlist() -> None:
    settings = load_settings()
    raw_dir = ONEPIECE_PROFILE.resolve_raw_dir(settings)
    seed = json.loads((raw_dir / "kr_seed_cards_rulings.json").read_text(encoding="utf-8"))
    catalog = seed["cards"]

    parsed = parse_onepiece_decklist("# Leader\n1xOP01-001\n# Deck\n4xOP01-016\n2xOP09-004")
    assert parsed["leader"] == [("OP01-001", 1)]
    assert parsed["main"] == [("OP01-016", 4), ("OP09-004", 2)]

    zoro_analysis = analyze_onepiece_deck(SAMPLE_ONEPIECE_DECKS["Red Zoro"], catalog)
    assert zoro_analysis.leader_count == 1
    assert zoro_analysis.main_count == 50
    assert zoro_analysis.leader_colors == ["Red"]
    assert zoro_analysis.counter_2000_count == 12
    assert not zoro_analysis.legality_violations
    assert not zoro_analysis.size_warnings
    assert "원피스 카드게임" in build_onepiece_deck_coach_prompt(zoro_analysis)

    # Illegal: Banned leader (OP02-117), color mismatch (OP01-016 Red in Black leader), >4 copies
    bad_deck = analyze_onepiece_deck(
        "# Leader\n1xOP02-117\n# Deck\n4xOP01-016\n5xOP06-086",
        catalog,
    )
    assert any("금지" in v for v in bad_deck.legality_violations)
    assert any("리더 색상" in v for v in bad_deck.legality_violations)
    assert any("4장 제한" in v for v in bad_deck.legality_violations)
    assert bad_deck.size_warnings  # 9 != 50

    o5 = compute_onepiece_opening_hand_metrics(50, 4, 12, 14, 20, hand_size=5)
    assert 0.3 < o5["searcher_1plus"] < 0.4
    assert 0.7 < o5["counter_2000_1plus"] < 0.8


def test_onepiece_battle_simulator_and_don_schedule() -> None:
    # Equal power attack succeeds; defender DON!! is ignored on opponent's turn with warning
    preset = ONEPIECE_BATTLE_PRESETS["상대 턴 DON!! 방어 오해 & 동점 어택 테스트"]
    sim_tie = simulate_onepiece_battle(**preset)
    assert sim_tie.is_valid
    assert sim_tie.attacker_total_power == 6000
    assert sim_tie.defender_total_power == 6000
    assert sim_tie.attack_succeeds is True
    assert sim_tie.needed_extra_counter == 1000
    assert any("자신의 턴 중" in w for w in sim_tie.warnings)
    assert "flowchart TD" in sim_tie.mermaid_diagram
    assert "원피스 카드게임" in build_onepiece_battle_ruling_prompt(sim_tie)

    # Defended when counter exceeds attack
    sim_def = simulate_onepiece_battle(**ONEPIECE_BATTLE_PRESETS["조로 리더 7000 어택 vs 5000 리더 (+2000 카운터 방어)"])
    assert sim_def.attacker_total_power == 7000
    assert sim_def.defender_total_power == 7000  # 5000 + 2000 = 7000 -> tie succeeds!
    assert sim_def.attack_succeeds is True

    sim_blocked = simulate_onepiece_battle(
        attacker_base_power=5000,
        attacker_don=2,
        defender_base_power=5000,
        counter_2000_cards=1,
        counter_1000_cards=1,
    )
    assert sim_blocked.defender_total_power == 8000
    assert sim_blocked.attack_succeeds is False
    assert sim_blocked.needed_extra_counter == 0

    # Turn 1 attack invalid
    sim_t1 = simulate_onepiece_battle(**ONEPIECE_BATTLE_PRESETS["선공 1턴 불법 어택 테스트"])
    assert not sim_t1.is_valid
    assert len(sim_t1.errors) == 1

    first_sched = get_don_turn_schedule(going_first=True)
    second_sched = get_don_turn_schedule(going_first=False)
    assert [r["가용 DON!!"] for r in first_sched] == [1, 3, 5, 7, 9, 10]
    assert first_sched[0]["카드 드로우"] == 0
    assert [r["가용 DON!!"] for r in second_sched] == [2, 4, 6, 8, 10, 10]
    assert second_sched[0]["카드 드로우"] == 1


def test_stage3_graph_with_onepiece_profile_blocks_yugioh_ood() -> None:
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
        [RouteDecision(route="out_of_domain", reason="유희왕 카드 질의는 원피스 카드게임 도메인 외입니다.", search_query="")]
    )
    graph = build_stage3_graph(
        retriever_fn=lambda _q, _f=None: [Document(page_content="should not run")],
        web_search_fn=lambda _q: [],
        llm=mock_llm,
        game_profile=ONEPIECE_PROFILE,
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
    assert "원피스 카드게임" in out["generation"]
    assert "원피스" in mock_llm.seen_system_prompts[0]


def test_onepiece_benchmark_cases_and_sample_report_valid() -> None:
    settings = load_settings()
    op_eval_dir = ONEPIECE_PROFILE.resolve_eval_dir(settings)
    cases = load_benchmark_cases(op_eval_dir / "benchmark_questions.json")
    assert len(cases) == 12
    assert {c.category for c in cases} == {"slang_rewrite", "ruling_exact", "live_meta", "out_of_domain"}

    report = load_report(op_eval_dir / "sample_report.json")
    assert report is not None
    assert set(report["summaries"].keys()) == {"1", "2", "3"}
