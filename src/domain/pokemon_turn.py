from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TurnActionType = Literal[
    "기본 배치",
    "진화",
    "이상한 사탕 진화",
    "서포트",
    "아이템",
    "스타디움",
    "에너지 부착",
    "후퇴",
    "특성",
    "공격",
]


class TurnAction(BaseModel):
    """Single action taken during a Pokémon TCG player's turn."""

    position: int = 1
    card_name: str
    action_type: TurnActionType = "아이템"
    effect_note: str = ""


class TurnSimulationResult(BaseModel):
    """Rule validation, sequential turn flow, and Mermaid diagram for Pokémon TCG turn actions."""

    actions: list[TurnAction] = Field(default_factory=list)
    is_turn1_going_first: bool = False
    is_valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    timeline_steps: list[dict[str, Any]] = Field(default_factory=list)
    mermaid_diagram: str = ""


POKEMON_TURN_PRESETS: dict[str, dict[str, Any]] = {
    "리자몽 ex 2턴 사탕 진화 & 연옥 지배": {
        "is_turn1_going_first": False,
        "actions": [
            {"card_name": "페퍼 (Arven)", "action_type": "서포트", "effect_note": "덱에서 이상한 사탕 + 도구 서치 (턴당 서포트 1회)"},
            {"card_name": "이상한 사탕 → 리자몽 ex", "action_type": "이상한 사탕 진화", "effect_note": "1턴 전에 낸 파이리를 리자몽 ex로 즉시 진화"},
            {"card_name": "리자몽 ex [연옥 지배]", "action_type": "특성", "effect_note": "덱에서 기본 불꽃 에너지 3장 가속 (수동 부착 제한과 별개)"},
            {"card_name": "구구 / 피죤투", "action_type": "후퇴", "effect_note": "배틀 포켓몬을 리자몽 ex로 교체 (턴당 후퇴 1회)"},
            {"card_name": "버닝 다크", "action_type": "공격", "effect_note": "180+ 데미지로 공격 선언 후 턴 종료"},
        ],
    },
    "선공 1턴 불법 서포트·진화·공격 테스트": {
        "is_turn1_going_first": True,
        "actions": [
            {"card_name": "네스트볼", "action_type": "아이템", "effect_note": "덱에서 파이리를 벤치에 배치 (선공 1턴 합법)"},
            {"card_name": "페퍼 (Arven)", "action_type": "서포트", "effect_note": "선공 첫 번째 차례에 서포트 사용 시도 (위반)"},
            {"card_name": "이상한 사탕 → 리자몽 ex", "action_type": "이상한 사탕 진화", "effect_note": "첫 번째 차례 진화 시도 (위반)"},
            {"card_name": "버닝 다크", "action_type": "공격", "effect_note": "선공 첫 번째 차례 공격 선언 시도 (위반)"},
        ],
    },
    "드래펄트 ex 팬텀 다이브 & 야느와르몽 연계": {
        "is_turn1_going_first": False,
        "actions": [
            {"card_name": "야느와르몽 [커스드 봄]", "action_type": "특성", "effect_note": "상대 포켓몬에 데미지 카운터 13개 올리고 자폭 기절"},
            {"card_name": "카운터 캐처", "action_type": "아이템", "effect_note": "프라이즈 열세 조건으로 상대 벤치 시스템 포켓몬 호출"},
            {"card_name": "기본 불꽃 에너지", "action_type": "에너지 부착", "effect_note": "드래펄트 ex에 패에서 에너지 1장 부착 (턴당 1회)"},
            {"card_name": "팬텀 다이브", "action_type": "공격", "effect_note": "배틀 200 데미지 + 벤치 데미지 카운터 6개(테라스탈 우회)"},
        ],
    },
}


def _safe_mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()


def simulate_pokemon_turn(
    raw_actions: list[TurnAction],
    is_turn1_going_first: bool = False,
) -> TurnSimulationResult:
    """Validate Pokémon TCG per-turn action limits, Turn-1 restrictions, and generate Mermaid flow."""
    actions = [a.model_copy(update={"position": idx}) for idx, a in enumerate(raw_actions, start=1)]
    if not actions:
        return TurnSimulationResult(
            actions=[],
            is_turn1_going_first=is_turn1_going_first,
            is_valid=True,
            mermaid_diagram="",
        )

    errors: list[str] = []
    warnings: list[str] = []

    supporter_count = 0
    energy_attach_count = 0
    retreat_count = 0
    stadium_count = 0
    attack_seen = False

    for act in actions:
        if attack_seen:
            errors.append(
                f"액션 #{act.position}({act.card_name}): 공격 선언 이후에는 같은 턴에 추가 액션을 할 수 없습니다 (공격으로 턴 종료)."
            )

        if is_turn1_going_first:
            if act.action_type == "서포트":
                errors.append(f"액션 #{act.position}({act.card_name}): 선공 첫 번째 차례에는 서포트를 사용할 수 없습니다.")
            elif act.action_type in ("진화", "이상한 사탕 진화"):
                errors.append(f"액션 #{act.position}({act.card_name}): 첫 번째 차례에는 포켓몬을 진화시킬 수 없습니다.")
            elif act.action_type == "공격":
                errors.append(f"액션 #{act.position}({act.card_name}): 선공 첫 번째 차례에는 기술로 공격할 수 없습니다.")

        if act.action_type == "서포트":
            supporter_count += 1
            if supporter_count > 1:
                errors.append(f"액션 #{act.position}({act.card_name}): 서포트는 1턴에 1장만 사용할 수 있습니다.")
        elif act.action_type == "에너지 부착":
            energy_attach_count += 1
            if energy_attach_count > 1:
                errors.append(
                    f"액션 #{act.position}({act.card_name}): 패에서의 수동 에너지 부착은 1턴에 1장만 가능합니다."
                )
        elif act.action_type == "후퇴":
            retreat_count += 1
            if retreat_count > 1:
                errors.append(f"액션 #{act.position}({act.card_name}): 배틀 포켓몬 후퇴는 1턴에 1회만 가능합니다.")
        elif act.action_type == "스타디움":
            stadium_count += 1
            if stadium_count > 1:
                errors.append(f"액션 #{act.position}({act.card_name}): 스타디움은 1턴에 1장만 내보낼 수 있습니다.")
        elif act.action_type == "공격":
            attack_seen = True

    if any(a.action_type == "이상한 사탕 진화" for a in actions) and not is_turn1_going_first:
        warnings.append(
            "이상한 사탕은 이번 턴에 새로 필드에 내보낸 기본 포켓몬에게는 사용할 수 없습니다(이전 턴부터 있던 포켓몬 대상)."
        )

    timeline_steps = [
        {
            "order": act.position,
            "card_name": act.card_name,
            "action_type": act.action_type,
            "effect_note": act.effect_note or "액션 처리",
        }
        for act in actions
    ]

    lines = ["flowchart TD"]
    for act in actions:
        label = _safe_mermaid_label(f"#{act.position} [{act.action_type}] {act.card_name}")
        lines.append(f'    ACT{act.position}["{label}"]')
    for idx in range(1, len(actions)):
        lines.append(f"    ACT{idx} --> ACT{idx + 1}")

    return TurnSimulationResult(
        actions=actions,
        is_turn1_going_first=is_turn1_going_first,
        is_valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        timeline_steps=timeline_steps,
        mermaid_diagram="\n".join(lines),
    )


def calculate_pokemon_damage(
    base_damage: int,
    apply_weakness: bool = False,
    apply_resistance: bool = False,
    flat_bonus: int = 0,
    flat_reduction: int = 0,
    is_bench_target: bool = False,
    target_is_tera: bool = False,
    is_damage_counters: bool = False,
) -> dict[str, Any]:
    """Calculate official Pokémon TCG final damage honoring Tera bench immunity and damage counters."""
    if is_damage_counters:
        final_dmg = max(0, int(base_damage))
        return {
            "final_damage": final_dmg,
            "counters": final_dmg // 10,
            "blocked_by_tera": False,
            "note": (
                "데미지 카운터 올리기는 기술의 '데미지'가 아니므로 테라스탈 벤치 면역, 약점, 저항력, 데미지 경감 효과를 모두 우회합니다."
            ),
        }

    if is_bench_target and target_is_tera:
        return {
            "final_damage": 0,
            "counters": 0,
            "blocked_by_tera": True,
            "note": "테라스탈(Tera) 포켓몬은 벤치에 있는 동안 기술의 데미지를 받지 않습니다(최종 0 데미지).",
        }

    dmg = max(0, int(base_damage) + int(flat_bonus))
    if not is_bench_target:
        if apply_weakness:
            dmg *= 2
        if apply_resistance:
            dmg = max(0, dmg - 30)
    dmg = max(0, dmg - max(0, int(flat_reduction)))

    note_parts = [f"기본/추가 {base_damage}+{flat_bonus}"]
    if is_bench_target:
        note_parts.append("벤치 포켓몬이므로 약점·저항력 미적용")
    else:
        if apply_weakness:
            note_parts.append("약점 ×2 적용")
        if apply_resistance:
            note_parts.append("저항력 -30 적용")
    if flat_reduction > 0:
        note_parts.append(f"경감 -{flat_reduction}")

    return {
        "final_damage": dmg,
        "counters": dmg // 10,
        "blocked_by_tera": False,
        "note": " → ".join(note_parts),
    }


def build_pokemon_turn_ruling_prompt(sim: TurnSimulationResult) -> str:
    """Create a structured Pokémon TCG official ruling question from a simulated turn."""
    turn_label = "선공 첫 번째 차례" if sim.is_turn1_going_first else "일반 차례 (2턴 이후)"
    action_lines = [
        f"- #{a.position} [{a.action_type}] {a.card_name}" + (f" — {a.effect_note}" if a.effect_note else "")
        for a in sim.actions
    ]
    return (
        f"다음 포켓몬 카드 게임(Pokémon TCG) [{turn_label}] 플레이 시퀀스의 공식 룰 적법성과 주의점을 판정해줘:\n"
        + "\n".join(action_lines)
        + "\n선공 1턴 제한, 서포트·에너지 부착·후퇴 턴당 1회 제한, 이상한 사탕 진화 조건, 특성 타이밍에 문제가 없는지 설명해줘."
    )
