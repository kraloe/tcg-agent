from __future__ import annotations

import json
from pathlib import Path

from src.domain.chain import (
    CHAIN_PRESETS,
    ChainLink,
    build_chain_ruling_prompt,
    infer_spell_speed,
    simulate_chain,
)
from src.domain.deck import (
    SAMPLE_OCG_DECK_TEXT,
    analyze_deck,
    build_deck_coach_prompt,
    compute_opening_hand_metrics,
    hypergeometric_at_least,
    hypergeometric_exact,
    parse_text_decklist,
    parse_ydk,
)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def _load_seed_cards() -> list[dict]:
    data = json.loads((RAW_DIR / "kr_seed_cards_rulings.json").read_text(encoding="utf-8"))
    return list(data.get("cards", []))


def test_parse_ydk_and_text_decklist() -> None:
    ydk = """#created by EDOPro
#main
14558127
14558127
24224830
#extra
29301450
!side
15693423
"""
    parsed_ydk = parse_ydk(ydk)
    assert parsed_ydk["main"] == [14558127, 14558127, 24224830]
    assert parsed_ydk["extra"] == [29301450]
    assert parsed_ydk["side"] == [15693423]

    parsed_text = parse_text_decklist("#main\n3x 하루 우라라\n무덤의 지명자 x2\n#extra\n에스:피 리틀나이트 1\n")
    assert parsed_text["main"] == [("하루 우라라", 3), ("무덤의 지명자", 2)]
    assert parsed_text["extra"] == [("에스:피 리틀나이트", 1)]


def test_analyze_deck_banlist_ocg_vs_tcg_and_sample_deck() -> None:
    cards = _load_seed_cards()

    # Sample deck passes OCG banlist and has 40 main deck cards
    sample_analysis = analyze_deck(SAMPLE_OCG_DECK_TEXT, cards, banlist_format="OCG")
    assert sample_analysis.main_count == 40
    assert sample_analysis.extra_count == 7
    assert sample_analysis.side_count == 6
    assert sample_analysis.banlist_violations == []
    assert sample_analysis.handtrap_count >= 12
    assert "금제 체크" in build_deck_coach_prompt(sample_analysis)

    # Maxx "C": OCG Semi-Limited (max 2), TCG Forbidden (max 0)
    violating_deck = "#main\n3x 증식의 G\n3x 무덤의 지명자\n"
    ocg_res = analyze_deck(violating_deck, cards, banlist_format="OCG")
    assert len(ocg_res.banlist_violations) == 2

    tcg_res = analyze_deck("#main\n1x 증식의 G\n", cards, banlist_format="TCG")
    assert len(tcg_res.banlist_violations) == 1
    assert "Forbidden" in tcg_res.banlist_violations[0]


def test_hypergeometric_probabilities_exact() -> None:
    # 40 cards, 3 copies, 5 card hand: P(X=0) = C(37,5)/C(40,5)
    p0 = hypergeometric_exact(40, 3, 5, 0)
    p1plus = hypergeometric_at_least(40, 3, 5, min_hits=1)
    assert abs((p0 + p1plus) - 1.0) < 1e-9
    assert 0.33 < p1plus < 0.34  # ~33.76%

    metrics = compute_opening_hand_metrics(40, starters=12, handtraps=12, bricks=2, hand_size=5)
    assert metrics["starter_1plus"] > 0.80
    assert metrics["handtrap_1plus"] > 0.80
    assert 0.70 < metrics["brick_0"] < 0.80


def test_infer_spell_speed_and_simulate_chain() -> None:
    assert infer_spell_speed("Counter Trap", "") == 3
    assert infer_spell_speed("Quick-Play Spell", "") == 2
    assert infer_spell_speed("Normal Trap", "") == 2
    assert infer_spell_speed("Effect Monster", "상대 턴에도 패에서 버리고 발동할 수 있다.") == 2
    assert infer_spell_speed("Normal Spell", "") == 1

    # Valid preset: Maxx C -> Ash -> Called by the Grave
    valid_links = [
        ChainLink(position=i + 1, **item)
        for i, item in enumerate(CHAIN_PRESETS["증식의 G → 하루 우라라 → 무덤의 지명자"])
    ]
    sim_ok = simulate_chain(valid_links)
    assert sim_ok.is_valid is True
    assert sim_ok.errors == []
    assert [s["chain_link"] for s in sim_ok.resolution_steps] == [3, 2, 1]
    assert "flowchart TD" in sim_ok.mermaid_diagram
    assert len(sim_ok.warnings) >= 2  # optional when + Called by the Grave warning
    assert "체인 1" in build_chain_ruling_prompt(sim_ok)

    # Invalid preset: SS2 after SS3 Counter Trap
    bad_links = [
        ChainLink(position=i + 1, **item)
        for i, item in enumerate(CHAIN_PRESETS["스펠 스피드 3 카운터 함정 불법 체인 테스트"])
    ]
    sim_bad = simulate_chain(bad_links)
    assert sim_bad.is_valid is False
    assert any("스펠 스피드" in err for err in sim_bad.errors)
