from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChainLink(BaseModel):
    """Single activated effect link in a Yu-Gi-Oh! chain stack."""

    position: int = 1
    card_name: str
    card_type: str = "Effect Monster"
    spell_speed: int = Field(default=1, ge=1, le=3)
    controller: Literal["자신", "상대"] = "자신"
    is_optional_when: bool = False
    effect_note: str = ""


class ChainSimulationResult(BaseModel):
    """Rule validation, reverse resolution steps, and Mermaid diagram for a chain stack."""

    links: list[ChainLink] = Field(default_factory=list)
    is_valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    resolution_steps: list[dict[str, Any]] = Field(default_factory=list)
    mermaid_diagram: str = ""


CHAIN_PRESETS: dict[str, list[dict[str, Any]]] = {
    "증식의 G → 하루 우라라 → 무덤의 지명자": [
        {
            "card_name": "증식의 G",
            "card_type": "Effect Monster",
            "spell_speed": 2,
            "controller": "상대",
            "is_optional_when": False,
            "effect_note": "패에서 묘지로 보내고 발동 (특수 소환 시 1드로우)",
        },
        {
            "card_name": "하루 우라라",
            "card_type": "Tuner Monster",
            "spell_speed": 2,
            "controller": "자신",
            "is_optional_when": True,
            "effect_note": "덱 드로우 효과를 포함하는 증식의 G를 무효로 하기 위해 패에서 버리고 발동",
        },
        {
            "card_name": "무덤의 지명자",
            "card_type": "Quick-Play Spell",
            "spell_speed": 2,
            "controller": "상대",
            "is_optional_when": False,
            "effect_note": "상대 묘지의 하루 우라라를 대상으로 제외 및 효과 무효화",
        },
    ],
    "초동 몬스터 효과 → 무한포영 → 말살의 지명자": [
        {
            "card_name": "스네이크아이 엑셀",
            "card_type": "Effect Monster",
            "spell_speed": 1,
            "controller": "자신",
            "is_optional_when": True,
            "effect_note": "일반/특수 소환 시 덱에서 화염 속성 레벨 1 몬스터 서치",
        },
        {
            "card_name": "무한포영",
            "card_type": "Normal Trap",
            "spell_speed": 2,
            "controller": "상대",
            "is_optional_when": False,
            "effect_note": "필드의 스네이크아이 엑셀을 대상으로 효과 무효화",
        },
        {
            "card_name": "말살의 지명자",
            "card_type": "Quick-Play Spell",
            "spell_speed": 2,
            "controller": "자신",
            "is_optional_when": False,
            "effect_note": "무한포영 선언 후 덱에서 제외하여 턴 종료시까지 효과 무효화",
        },
    ],
    "스펠 스피드 3 카운터 함정 불법 체인 테스트": [
        {
            "card_name": "무덤의 지명자",
            "card_type": "Quick-Play Spell",
            "spell_speed": 2,
            "controller": "자신",
            "is_optional_when": False,
            "effect_note": "묘지 몬스터 제외",
        },
        {
            "card_name": "신의 심판",
            "card_type": "Counter Trap",
            "spell_speed": 3,
            "controller": "상대",
            "is_optional_when": False,
            "effect_note": "마법 카드의 발동 무효 및 파괴",
        },
        {
            "card_name": "하루 우라라",
            "card_type": "Tuner Monster",
            "spell_speed": 2,
            "controller": "자신",
            "is_optional_when": True,
            "effect_note": "카운터 함정(SS3)에 SS2 몬스터 효과로 체인 시도",
        },
    ],
}


def infer_spell_speed(card_type: str, desc: str = "") -> int:
    """Infer Yu-Gi-Oh! Spell Speed (1, 2, or 3) from card type and effect text."""
    ct = (card_type or "").lower()
    text = (desc or "").lower()
    if "counter" in ct or "카운터" in ct:
        return 3
    if "quick-play" in ct or "속공" in ct or "trap" in ct or "함정" in ct:
        return 2
    if any(
        cue in text
        for cue in (
            "quick effect",
            "either player's turn",
            "상대 턴에도",
            "프리체인",
            "패에서 버리고",
            "패에서 묘지로 보내고",
        )
    ):
        return 2
    return 1


def _safe_mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()


def simulate_chain(raw_links: list[ChainLink]) -> ChainSimulationResult:
    """Validate Spell Speed ordering and compute reverse chain resolution steps & Mermaid chart."""
    links = [link.model_copy(update={"position": idx}) for idx, link in enumerate(raw_links, start=1)]
    if not links:
        return ChainSimulationResult(links=[], is_valid=True, mermaid_diagram="")

    errors: list[str] = []
    warnings: list[str] = []

    for idx, link in enumerate(links):
        if idx > 0:
            prev = links[idx - 1]
            if link.spell_speed < 2:
                errors.append(
                    f"체인 {link.position}({link.card_name})은 스펠 스피드 1이므로 체인 2 이후에 발동할 수 없습니다."
                )
            elif link.spell_speed < prev.spell_speed:
                errors.append(
                    f"체인 {link.position}({link.card_name}, SS{link.spell_speed})는 "
                    f"이전 체인 {prev.position}({prev.card_name}, SS{prev.spell_speed})보다 스펠 스피드가 낮아 체인할 수 없습니다."
                )
        if idx >= 1 and link.is_optional_when:
            warnings.append(
                f"체인 {link.position}({link.card_name})은 '~때, ~할 수 있다' 임의 효과입니다. "
                "발동 조건 직후가 아니면 타이밍을 놓칠 수 있으니 직전 처리 시점을 확인하세요."
            )

    names_lower = [l.card_name.lower() for l in links]
    if any("무덤의 지명자" in n or "called by the grave" in n for n in names_lower) and any(
        "하루 우라라" in n or "ash blossom" in n or "증식의 g" in n or "maxx" in n for n in names_lower
    ):
        warnings.append(
            "무덤의 지명자는 체인 역순으로 먼저 해결되어 대상 몬스터를 제외하고, 이후 체인의 동일 명칭 카드 효과를 무효화합니다."
        )

    resolution_steps: list[dict[str, Any]] = []
    reversed_links = list(reversed(links))
    for order, link in enumerate(reversed_links, start=1):
        resolution_steps.append(
            {
                "order": order,
                "chain_link": link.position,
                "card_name": link.card_name,
                "controller": link.controller,
                "spell_speed": link.spell_speed,
                "effect_note": link.effect_note or "효과 처리 진행",
            }
        )

    lines = ["flowchart TD"]
    for link in links:
        act_label = _safe_mermaid_label(
            f"발동 CL{link.position}: [{link.controller}] {link.card_name} (SS{link.spell_speed})"
        )
        lines.append(f'    ACT{link.position}["{act_label}"]')
    for idx in range(1, len(links)):
        lines.append(f"    ACT{idx} --> ACT{idx + 1}")

    for step in resolution_steps:
        cl = step["chain_link"]
        res_label = _safe_mermaid_label(
            f"해결 {step['order']}: CL{cl} {step['card_name']} 처리"
        )
        lines.append(f'    RES{cl}["{res_label}"]')

    lines.append(f"    ACT{len(links)} -.->|역순 해결 시작| RES{reversed_links[0].position}")
    for idx in range(len(reversed_links) - 1):
        lines.append(f"    RES{reversed_links[idx].position} --> RES{reversed_links[idx + 1].position}")

    return ChainSimulationResult(
        links=links,
        is_valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        resolution_steps=resolution_steps,
        mermaid_diagram="\n".join(lines),
    )


def build_chain_ruling_prompt(sim: ChainSimulationResult) -> str:
    """Create a structured Yu-Gi-Oh! official ruling question from a simulated chain stack."""
    stack_lines = [
        f"- 체인 {l.position}: [{l.controller}] {l.card_name} ({l.card_type}, 스펠 스피드 {l.spell_speed})"
        + (f" — {l.effect_note}" if l.effect_note else "")
        for l in sim.links
    ]
    return (
        "다음 유희왕 체인 상황의 공식 재정과 최종 효과 처리 결과를 판정해줘:\n"
        + "\n".join(stack_lines)
        + "\n체인이 적법한지, 역순 해결 시 어떤 효과가 무효되거나 불발되는지, "
        "그리고 주의할 재정 포인트를 설명해줘."
    )
