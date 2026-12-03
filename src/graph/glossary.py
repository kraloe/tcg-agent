from __future__ import annotations

YUGIOH_SLANG_GLOSSARY: dict[str, str] = {
    "패트랩": "패에서 버리고 또는 묘지로 보내고 발동하는 몬스터 효과 / 패에서 발동하는 함정",
    "케어": "상대 카드의 효과 무효화 또는 발동 차단",
    "무덤 부활": "묘지의 몬스터를 특수 소환",
    "무덤": "묘지",
    "퍼미션": "카드의 발동 또는 효과를 무효로 한다",
    "서치": "덱에서 카드를 패에 넣는다",
    "덤핑": "덱에서 카드를 묘지로 보낸다",
    "바운스": "필드의 카드를 패 또는 덱으로 되돌린다",
    "초동": "일반 소환 또는 특수 소환 시 덱에서 카드를 패에 넣거나 특수 소환하여 전개를 시작하는 카드",
    "견제": "상대 턴에도 발동할 수 있는 방해·제외·파괴·무효 효과",
    "돌파": "상대 필드의 앞면 표시 몬스터 효과 무효화 또는 필드 카드 파괴",
    "프리체인": "상대 턴에도 발동할 수 있다",
    "대상 내성": "효과의 대상으로 할 수 없다",
    "파괴 내성": "상대의 효과로는 파괴되지 않는다",
}


def format_glossary_for_prompt() -> str:
    """Format the Yu-Gi-Oh! slang-to-official-term glossary for the Rewrite prompt."""
    return "\n".join(
        f"- `{slang}` → {official}" for slang, official in YUGIOH_SLANG_GLOSSARY.items()
    )
