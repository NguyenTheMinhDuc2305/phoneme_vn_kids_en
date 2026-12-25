"""Mine weak-supervision word & phoneme hints from Educa Vietnamese feedback text.

Hardened against real Educa `ft_ispeak_audio.ai_result_data.feedback` patterns observed
in the 160-clip pilot audit:
  - Splits clauses on Vietnamese contrast/conditional markers (`tuy nhiên`, `nhưng`,
    `dù vậy`, `lần sau`, `nếu`, `chỉ cần`, `bù lại`, `bên cạnh đó`, `song`, `còn`).
  - Strips trailing conditional goal phrases (`để ...`, `thì ... sẽ ...`, `là ... sẽ ...`,
    `cô tin con sẽ ...`) BEFORE checking positive cues so praise about a future goal never
    mislabels a weak word as `good_words`.
  - Extracts both `/ipa/` slash hints AND plain Vietnamese hints (`âm cuối k ở từ ...`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Sequence

from phoneme_vn_kids.ipa_standard import arpabet_to_standard_ipa

_NEG_CUES = (
    "cần chú ý",
    "chú ý",
    "lưu ý",
    "chưa rõ",
    "chưa chuẩn",
    "chưa chính xác",
    "lần sau",
    "nhớ đọc",
    "bị ngọng",
    "hơi lẫn",
    "lẫn sang",
    "nhầm sang",
    "đọc nhầm",
    "nói nhầm",
    "bị nhầm",
    "tránh đọc",
    "không đọc",
    "không thêm",
    "chưa thêm",
    "bỏ sót",
    "bỏ lỡ",
    "thay vì",
    "thiếu âm",
    "mất âm",
    "đọc đủ âm",
    "thêm âm",
    "cần sửa",
    "sửa lại",
    "sửa từ",
    "cần dứt khoát",
    "đọc dứt khoát",
    "đừng để",
    "cần cải thiện",
    "không đọc lẫn",
    "nghe gần giống",
    "nghe hơi giống",
    "nghe giống như",
    "xem lại",
    "phát âm rõ",
)

_POS_CUES = (
    "rất rõ ràng",
    "rất rõ",
    "khá rõ",
    "to và rõ",
    "to rõ",
    "rõ ràng",
    "rõ và hay",
    "rõ và tự tin",
    "rất tốt",
    "rất hay",
    "rất tự tin",
    "chuẩn xác",
    "chính xác",
    "khá tốt",
    "tự nhiên",
    "trôi chảy",
    "lưu loát",
    "dễ nghe",
    "đúng trọng âm",
)

# Split clauses on punctuation OR Vietnamese contrast / conditional / transition markers
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:"
    r"[.!?;]\s*"
    r"|,\s*(?:tuy nhiên|nhưng|dù vậy|lần sau|song|nếu|chỉ cần|bù lại|bên cạnh đó|mặt khác|còn)\b"
    r"|\s+(?:tuy nhiên|nhưng|dù vậy|bù lại|bên cạnh đó)\s+"
    r")",
    flags=re.IGNORECASE,
)

# Trailing goal/future clause (e.g. "để câu nói chính xác hơn", "thì bài nói sẽ rất tốt", "cô tin con sẽ ...")
_TRAILING_GOAL_RE = re.compile(
    r"(?:\bđể\b|\bthì\b|\blà\s+(?:cách|câu|phần|bài)\b|\bcô tin\b|\bcon sẽ\b|\bsẽ\s+(?:tốt|xuất sắc|chính xác|hoàn thiện|tự nhiên)).*$",
    flags=re.IGNORECASE,
)

_IPA_SLASH_RE = re.compile(r"/([^/\s]{1,6})/")
_VN_PLAIN_PHONE_RE = re.compile(
    r"âm\s+(?:cuối|đuôi|đầu)\s+([a-zʃŋθðʒ]{1,2})\s+(?:ở|trong|của|vào)",
    flags=re.IGNORECASE,
)


@dataclass
class FeedbackHints:
    weak_words: List[str] = field(default_factory=list)
    good_words: List[str] = field(default_factory=list)
    flagged_ipa_tokens: List[str] = field(default_factory=list)
    weak_phone_indices: List[int] = field(default_factory=list)
    good_phone_indices: List[int] = field(default_factory=list)


def _normalize_word(w: str) -> str:
    return re.sub(r"[^a-z']", "", w.lower())


def mine_educa_feedback(
    feedback_text: str,
    target_words: Sequence[str],
    word_phone_counts: Sequence[int],
    canonical_phones: Sequence[str],
) -> FeedbackHints:
    """Extract weak/good words and phone indices from Educa Vietnamese feedback."""
    fb = (feedback_text or "").strip()
    if not fb or not target_words:
        return FeedbackHints()

    word_spans: List[tuple[int, int, str]] = []
    offset = 0
    for w, cnt in zip(target_words, word_phone_counts):
        word_spans.append((offset, offset + cnt, _normalize_word(w)))
        offset += cnt

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(fb) if c.strip()]
    weak_word_set: set[str] = set()
    good_word_set: set[str] = set()
    ipa_hints: List[str] = []

    for clause in clauses:
        # Remove trailing future/goal phrase before polarity detection
        core_clause = _TRAILING_GOAL_RE.sub("", clause).strip()
        if not core_clause:
            continue
        cl_low = core_clause.lower()

        has_neg = any(cue in cl_low for cue in _NEG_CUES)
        has_pos = any(cue in cl_low for cue in _POS_CUES)

        if has_neg:
            for m in _IPA_SLASH_RE.findall(core_clause):
                sym = m.strip().lower()
                if sym and sym not in ipa_hints:
                    ipa_hints.append(sym)
            for m in _VN_PLAIN_PHONE_RE.findall(core_clause):
                sym = m.strip().lower()
                if sym and sym not in ipa_hints:
                    ipa_hints.append(sym)

        # Find target English words mentioned in this core clause
        # Ignore ultra-short 1-letter words ("a", "i") unless explicitly quoted
        mentioned: List[str] = []
        for _, _, nw in word_spans:
            if not nw:
                continue
            if len(nw) <= 1:
                if f'"{nw}"' in cl_low or f"'{nw}'" in cl_low:
                    mentioned.append(nw)
                continue
            if re.search(rf"(?<![a-z']){re.escape(nw)}(?![a-z'])", cl_low):
                mentioned.append(nw)

        if not mentioned:
            continue

        if has_neg and not has_pos:
            weak_word_set.update(mentioned)
        elif has_pos and not has_neg:
            good_word_set.update(mentioned)
        elif has_neg and has_pos:
            first_neg_pos = min(cl_low.find(c) for c in _NEG_CUES if c in cl_low)
            for nw in mentioned:
                m = re.search(rf"(?<![a-z']){re.escape(nw)}(?![a-z'])", cl_low)
                if m is None:
                    continue
                if m.start() >= first_neg_pos:
                    weak_word_set.add(nw)
                else:
                    good_word_set.add(nw)

    # Conservative conflict resolution: never mark a weak word as good
    good_word_set -= weak_word_set

    weak_phone_indices: List[int] = []
    good_phone_indices: List[int] = []
    for s, e, nw in word_spans:
        if nw in weak_word_set:
            if ipa_hints:
                matched_local = [
                    idx
                    for idx in range(s, min(e, len(canonical_phones)))
                    if arpabet_to_standard_ipa(canonical_phones[idx]).rstrip("ːr")
                    in {h.rstrip("ːr") for h in ipa_hints}
                ]
                weak_phone_indices.extend(matched_local if matched_local else list(range(s, e)))
            else:
                weak_phone_indices.extend(range(s, e))
        elif nw in good_word_set:
            good_phone_indices.extend(range(s, e))

    return FeedbackHints(
        weak_words=sorted(weak_word_set),
        good_words=sorted(good_word_set),
        flagged_ipa_tokens=ipa_hints,
        weak_phone_indices=sorted(set(weak_phone_indices)),
        good_phone_indices=sorted(set(good_phone_indices)),
    )
