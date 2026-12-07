from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

MTGSpeed = Literal["Instant / Flash", "Sorcery Speed", "Activated / Triggered Ability"]


class StackItem(BaseModel):
    """Single spell or ability placed onto the MTG stack."""

    position: int = 1
    card_name: str
    speed: MTGSpeed = "Instant / Flash"
    controller: Literal["자신", "상대"] = "자신"
    mana_cost: str = ""
    is_uncounterable: bool = False
    effect_note: str = ""


class StackSimulationResult(BaseModel):
    """MTG stack legality validation, LIFO resolution order, and Mermaid diagram."""

    items: list[StackItem] = Field(default_factory=list)
    is_valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    resolution_steps: list[dict[str, Any]] = Field(default_factory=list)
    mermaid_diagram: str = ""


MTG_STACK_PRESETS: dict[str, list[dict[str, Any]]] = {
    "번개 → 주문 무효화 → 강제 의지": [
        {
            "card_name": "Lightning Bolt (번개)",
            "speed": "Instant / Flash",
            "controller": "자신",
            "mana_cost": "{R}",
            "is_uncounterable": False,
            "effect_note": "상대 생물(또는 플레이어)에게 피해 3점",
        },
        {
            "card_name": "Counterspell (주문 무효화)",
            "speed": "Instant / Flash",
            "controller": "상대",
            "mana_cost": "{U}{U}",
            "is_uncounterable": False,
            "effect_note": "스택 위의 Lightning Bolt를 대상으로 무효화 시도",
        },
        {
            "card_name": "Force of Will (강제 의지)",
            "speed": "Instant / Flash",
            "controller": "자신",
            "mana_cost": "대체 비용(생명 1 + 청색 카드 추방)",
            "is_uncounterable": False,
            "effect_note": "상대의 Counterspell을 대상으로 무효화",
        },
    ],
    "Entomb + Reanimate vs 순간마법 무덤 견제": [
        {
            "card_name": "Reanimate (생명력 흡수)",
            "speed": "Sorcery Speed",
            "controller": "자신",
            "mana_cost": "{B}",
            "is_uncounterable": False,
            "effect_note": "무덤의 Atraxa, Grand Unifier를 대상으로 지정",
        },
        {
            "card_name": "무덤 추방 능력 (예: Relic / Endurance)",
            "speed": "Instant / Flash",
            "controller": "상대",
            "mana_cost": "{1} / Evoke",
            "is_uncounterable": False,
            "effect_note": "스택에 응답해 대상 생물을 무덤에서 추방 (대상 상실 Fizzle 유도)",
        },
    ],
    "집중마법 불법 스택 테스트": [
        {
            "card_name": "The One Ring (절대 반지)",
            "speed": "Sorcery Speed",
            "controller": "자신",
            "mana_cost": "{4}",
            "is_uncounterable": False,
            "effect_note": "비어 있는 스택에 마법물체 주문 발동",
        },
        {
            "card_name": "Wrath of God (신의 분노)",
            "speed": "Sorcery Speed",
            "controller": "상대",
            "mana_cost": "{2}{W}{W}",
            "is_uncounterable": False,
            "effect_note": "스택이 비어 있지 않을 때 집중마법(Sorcery Speed) 발동 시도",
        },
    ],
}


def infer_mtg_speed(card_type: str, desc: str = "") -> MTGSpeed:
    """Infer MTG timing speed from type line and oracle text."""
    ct = (card_type or "").lower()
    text = (desc or "").lower()
    if "instant" in ct or "flash" in text or "섬광" in text:
        return "Instant / Flash"
    if ":" in desc and not ct:
        return "Activated / Triggered Ability"
    return "Sorcery Speed"


def _safe_mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()


def simulate_mtg_stack(raw_items: list[StackItem]) -> StackSimulationResult:
    """Validate MTG stack timing rules and compute LIFO resolution steps & Mermaid chart."""
    items = [item.model_copy(update={"position": idx}) for idx, item in enumerate(raw_items, start=1)]
    if not items:
        return StackSimulationResult(items=[], is_valid=True, mermaid_diagram="")

    errors: list[str] = []
    warnings: list[str] = []

    for idx, item in enumerate(items):
        if idx > 0 and item.speed == "Sorcery Speed":
            errors.append(
                f"스택 #{item.position}({item.card_name})은 집중마법 타이밍(Sorcery Speed)이므로 "
                "스택이 비어 있지 않은 상태에서는 발동할 수 없습니다 (유효한 Flash 효과가 없는 한 불가)."
            )

    if any(i.is_uncounterable for i in items) and any(
        "counter" in i.card_name.lower() or "무효" in i.card_name or "force of will" in i.card_name.lower()
        for i in items
    ):
        warnings.append(
            "무효화 불가(Can't be countered) 주문은 Counterspell 등의 대상으로 지정할 수는 있지만 해결 시 무효화되지 않습니다."
        )

    if len(items) >= 2:
        warnings.append(
            "MTG 스택은 한 번에 하나씩(LIFO) 해결되며, 각 항목이 해결될 때마다 상태 기반 행동(SBA) 체크 후 모든 플레이어에게 우선권이 다시 주어집니다."
        )

    reversed_items = list(reversed(items))
    resolution_steps: list[dict[str, Any]] = []
    for order, item in enumerate(reversed_items, start=1):
        resolution_steps.append(
            {
                "order": order,
                "stack_pos": item.position,
                "card_name": item.card_name,
                "controller": item.controller,
                "speed": item.speed,
                "effect_note": item.effect_note or "오라클 효과 해결 (SBA & 우선권 체크)",
            }
        )

    lines = ["flowchart TD"]
    for item in items:
        cast_label = _safe_mermaid_label(
            f"적재 #{item.position}: [{item.controller}] {item.card_name} ({item.speed})"
        )
        lines.append(f'    CAST{item.position}["{cast_label}"]')
    for idx in range(1, len(items)):
        lines.append(f"    CAST{idx} --> CAST{idx + 1}")

    for step in resolution_steps:
        sp = step["stack_pos"]
        res_label = _safe_mermaid_label(
            f"해결 {step['order']}: #{sp} {step['card_name']}"
        )
        lines.append(f'    RES{sp}["{res_label}"]')

    lines.append(f"    CAST{len(items)} -.->|LIFO 해결 & 우선권 체크| RES{reversed_items[0].position}")
    for idx in range(len(reversed_items) - 1):
        lines.append(f"    RES{reversed_items[idx].position} --> RES{reversed_items[idx + 1].position}")

    return StackSimulationResult(
        items=items,
        is_valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        resolution_steps=resolution_steps,
        mermaid_diagram="\n".join(lines),
    )


def build_mtg_stack_ruling_prompt(sim: StackSimulationResult) -> str:
    """Create a structured MTG Comprehensive Rules question from a simulated stack."""
    stack_lines = [
        f"- 스택 #{i.position}: [{i.controller}] {i.card_name} ({i.speed})"
        + (f" — {i.effect_note}" if i.effect_note else "")
        for i in sim.items
    ]
    return (
        "다음 매직: 더 개더링(MTG) 스택 상황의 공식 룰(Comprehensive Rules)과 최종 해결 결과를 판정해줘:\n"
        + "\n".join(stack_lines)
        + "\n발동 타이밍과 우선권이 적법한지, LIFO 역순 해결 시 대상 상실(Fizzle)·무효화·상태 기반 행동(SBA)이 "
        "어떻게 적용되는지 설명해줘."
    )
