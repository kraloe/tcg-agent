from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BattleSimulationResult(BaseModel):
    """One Piece Card Game 4-step battle calculation, rule validation, and Mermaid flow."""

    attacker_name: str
    defender_name: str
    attacker_total_power: int
    defender_total_power: int
    attack_succeeds: bool
    needed_extra_counter: int
    is_valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    battle_steps: list[dict[str, Any]] = Field(default_factory=list)
    mermaid_diagram: str = ""


ONEPIECE_BATTLE_PRESETS: dict[str, dict[str, Any]] = {
    "조로 리더 7000 어택 vs 5000 리더 (+2000 카운터 방어)": {
        "attacker_name": "롤로노아 조로 (리더)",
        "attacker_base_power": 5000,
        "attacker_don": 2,
        "attacker_effect_bonus": 0,
        "defender_name": "상대 리더",
        "defender_base_power": 5000,
        "defender_don": 0,
        "defender_is_leader": True,
        "used_blocker": False,
        "blocker_name": "",
        "blocker_power": 1000,
        "counter_2000_cards": 1,
        "counter_1000_cards": 0,
        "event_counter_bonus": 0,
        "is_turn1": False,
        "has_double_attack": False,
        "has_banish": False,
    },
    "상대 턴 DON!! 방어 오해 & 동점 어택 테스트": {
        "attacker_name": "롤로노아 조로 (OP01-025 속공)",
        "attacker_base_power": 5000,
        "attacker_don": 0,
        "attacker_effect_bonus": 1000,
        "defender_name": "상대 6000 캐릭터 (DON!! 1장 부여 상태)",
        "defender_base_power": 6000,
        "defender_don": 1,
        "defender_is_leader": False,
        "used_blocker": False,
        "blocker_name": "",
        "blocker_power": 1000,
        "counter_2000_cards": 0,
        "counter_1000_cards": 0,
        "event_counter_bonus": 0,
        "is_turn1": False,
        "has_double_attack": False,
        "has_banish": False,
    },
    "선공 1턴 불법 어택 테스트": {
        "attacker_name": "롤로노아 조로 (리더)",
        "attacker_base_power": 5000,
        "attacker_don": 1,
        "attacker_effect_bonus": 0,
        "defender_name": "상대 리더",
        "defender_base_power": 5000,
        "defender_don": 0,
        "defender_is_leader": True,
        "used_blocker": False,
        "blocker_name": "",
        "blocker_power": 1000,
        "counter_2000_cards": 0,
        "counter_1000_cards": 0,
        "event_counter_bonus": 0,
        "is_turn1": True,
        "has_double_attack": False,
        "has_banish": False,
    },
}


def get_don_turn_schedule(going_first: bool = True) -> list[dict[str, int]]:
    """Return official One Piece Card Game DON!! curve for Turns 1-6."""
    totals = [1, 3, 5, 7, 9, 10] if going_first else [2, 4, 6, 8, 10, 10]
    rows: list[dict[str, int]] = []
    for turn, total_don in enumerate(totals, start=1):
        rows.append(
            {
                "턴": turn,
                "가용 DON!!": total_don,
                "카드 드로우": 0 if (going_first and turn == 1) else 1,
            }
        )
    return rows


def _safe_mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()


def simulate_onepiece_battle(
    *,
    attacker_name: str = "공격자",
    attacker_base_power: int = 5000,
    attacker_don: int = 0,
    attacker_effect_bonus: int = 0,
    defender_name: str = "상대 리더",
    defender_base_power: int = 5000,
    defender_don: int = 0,
    defender_is_leader: bool = True,
    used_blocker: bool = False,
    blocker_name: str = "블로커",
    blocker_power: int = 1000,
    counter_2000_cards: int = 0,
    counter_1000_cards: int = 0,
    event_counter_bonus: int = 0,
    is_turn1: bool = False,
    has_double_attack: bool = False,
    has_banish: bool = False,
) -> BattleSimulationResult:
    """Simulate One Piece Card Game 4-step battle resolution with official DON!! & tie rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if is_turn1:
        errors.append(
            "선공·후공 모두 자신의 첫 번째 턴에는 리더 및 캐릭터로 어택을 선언할 수 없습니다([속공] 포함 불가)."
        )

    if defender_don > 0:
        warnings.append(
            f"방어 측 카드에 DON!! {defender_don}장이 부여되어 있으나, DON!! +1000 파워는 [자신의 턴 중]에만 적용되므로 "
            "상대 턴 방어 계산에는 +0으로 처리됩니다."
        )

    atk_total = max(0, int(attacker_base_power)) + max(0, int(attacker_don)) * 1000 + int(attacker_effect_bonus)

    target_name = blocker_name.strip() or "블로커" if used_blocker else defender_name
    base_def = max(0, int(blocker_power)) if used_blocker else max(0, int(defender_base_power))
    counter_total = (
        max(0, int(counter_2000_cards)) * 2000
        + max(0, int(counter_1000_cards)) * 1000
        + max(0, int(event_counter_bonus))
    )
    def_total = base_def + counter_total

    attack_succeeds = atk_total >= def_total
    needed_extra = (atk_total - def_total + 1000) if attack_succeeds else 0

    if atk_total == def_total:
        warnings.append(
            f"공격 파워({atk_total})와 방어 파워({def_total})가 동점이므로 공격 측 승리 규칙(공격자 ≥ 방어자)에 의해 어택이 성공합니다."
        )

    if attack_succeeds and not used_blocker and defender_is_leader:
        if has_banish:
            warnings.append("[배니시] 적용: 상대 라이프 카드는 패로 가지 않고 즉시 트래시되며 [트리거]도 발동할 수 없습니다.")
        if has_double_attack:
            warnings.append("[더블 어택] 적용: 상대 라이프 2장을 1장씩 순차 처리하며(첫 장 트리거 우선 해결) 데미지를 줍니다.")

    block_note = (
        f"블로커 '{target_name}' 레스트로 대상 변경 (기본 파워 {base_def})"
        if used_blocker
        else "블로커 미사용 — 원래 대상 유지"
    )
    outcome_note = (
        "어택 성공 (리더 라이프 데미지 또는 캐릭터 K.O.)"
        if attack_succeeds
        else f"방어 성공 (방어 파워 {def_total} > 공격 파워 {atk_total})"
    )

    battle_steps = [
        {
            "step": "1. 어택 스텝",
            "detail": f"{attacker_name} 어택 선언 → 총 공격 파워 {atk_total} (기본 {attacker_base_power} + DON!! {attacker_don * 1000} + 효과 {attacker_effect_bonus:+d})",
        },
        {"step": "2. 블록 스텝", "detail": block_note},
        {
            "step": "3. 카운터 스텝",
            "detail": f"카운터 합계 +{counter_total} (+2000×{counter_2000_cards}, +1000×{counter_1000_cards}, 이벤트 +{event_counter_bonus}) → 최종 방어 파워 {def_total}",
        },
        {"step": "4. 데미지 스텝", "detail": outcome_note},
    ]

    lines = [
        "flowchart TD",
        f'    S1["{_safe_mermaid_label(f"1. 어택: {attacker_name} ({atk_total})")}"]',
        f'    S2["{_safe_mermaid_label(f"2. 블록: {target_name} (기본 {base_def})")}"]',
        f'    S3["{_safe_mermaid_label(f"3. 카운터 +{counter_total} → 방어 {def_total}")}"]',
        f'    S4["{_safe_mermaid_label(f"4. 판정: {outcome_note}")}"]',
        "    S1 --> S2 --> S3 --> S4",
    ]

    return BattleSimulationResult(
        attacker_name=attacker_name,
        defender_name=target_name,
        attacker_total_power=atk_total,
        defender_total_power=def_total,
        attack_succeeds=attack_succeeds,
        needed_extra_counter=needed_extra,
        is_valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        battle_steps=battle_steps,
        mermaid_diagram="\n".join(lines),
    )


def build_onepiece_battle_ruling_prompt(sim: BattleSimulationResult) -> str:
    """Create a structured One Piece Card Game ruling prompt from a battle simulation."""
    step_lines = "\n".join(f"- {s['step']}: {s['detail']}" for s in sim.battle_steps)
    return (
        "다음 원피스 카드게임(OPCG) 배틀 상황의 공식 룰과 최종 결과를 판정해줘:\n"
        f"{step_lines}\n"
        "동점 판정, DON!! 파워의 [자신의 턴 중] 제한, 블로커/카운터/트리거·배니시·더블 어택 처리 주의점을 설명해줘."
    )
