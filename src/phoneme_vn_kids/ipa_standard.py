"""Standard International US-IPA (41 symbols) mapping from CMUdict ARPAbet + lexical stress.

Uses strict Unicode IPA symbols (`ʃ`, `ŋ`, `oʊ`, `ɛ`, `tʃ`, `dʒ`, `ɡ`) and preserves the
two stressed/unstressed distinctions from CMUdict:
  - AH1 / AH2 -> ʌ   vs   AH0 -> ə
  - ER1 / ER2 -> ɜːr vs   ER0 -> ər
"""

from __future__ import annotations

from typing import Dict, List, Sequence

# 39 base ARPAbet phones -> Standard International US-IPA
BASE_ARPABET_TO_STANDARD_IPA: Dict[str, str] = {
    "AA": "ɑː",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔː",
    "AW": "aʊ",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ɜːr",
    "EY": "eɪ",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "iː",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "r",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "uː",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

# Complete 41-symbol standard US-IPA inventory
STANDARD_US_IPA_41: List[str] = sorted(
    set(BASE_ARPABET_TO_STANDARD_IPA.values()) | {"ə", "ər"}
)


def arpabet_to_standard_ipa(phone: str) -> str:
    """Convert an ARPAbet symbol (with optional stress 0/1/2) to strict International US-IPA.

    Examples:
        "AH1" -> "ʌ", "AH0" -> "ə"
        "ER1" -> "ɜːr", "ER0" -> "ər"
        "SH"  -> "ʃ", "NG" -> "ŋ", "OW1" -> "oʊ", "EH1" -> "ɛ"
    """
    p = phone.strip().upper()
    if not p:
        return ""
    stress = -1
    if p[-1] in ("0", "1", "2"):
        stress = int(p[-1])
        base = p[:-1]
    else:
        base = p

    if base == "AH":
        return "ə" if stress == 0 else "ʌ"
    if base == "ER":
        return "ər" if stress == 0 else "ɜːr"
    return BASE_ARPABET_TO_STANDARD_IPA.get(base, base.lower())


def phones_to_ipa_string(phones: Sequence[str], with_stress_mark: bool = False) -> str:
    """Render a word's ARPAbet sequence as a standard IPA string (optional primary stress ˈ)."""
    parts: List[str] = []
    for ph in phones:
        sym = arpabet_to_standard_ipa(ph)
        if with_stress_mark and ph.strip().endswith("1"):
            parts.append("ˈ" + sym)
        else:
            parts.append(sym)
    return "".join(parts)
