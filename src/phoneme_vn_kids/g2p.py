"""Lightweight CPU Grapheme-to-Phoneme (G2P) and ARPAbet <-> IPA mapping utilities."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import cmudict

# 39 standard CMU ARPAbet phones (stress-stripped)
ARPABET_39 = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]

# TIMIT 61 -> CMU 39 folding table
TIMIT_TO_ARPABET39: Dict[str, str] = {
    "aa": "AA", "ao": "AA", "ax": "AH", "ax-h": "AH", "axr": "ER",
    "ae": "AE", "ah": "AH", "aw": "AW", "ay": "AY",
    "b": "B", "bcl": "", "ch": "CH", "d": "D", "dcl": "", "dh": "DH",
    "dx": "D", "eh": "EH", "el": "L", "em": "M", "en": "N", "eng": "NG",
    "epi": "", "er": "ER", "ey": "EY", "f": "F", "g": "G", "gcl": "",
    "h#": "", "hh": "HH", "hv": "HH", "ih": "IH", "ix": "IH", "iy": "IY",
    "jh": "JH", "k": "K", "kcl": "", "l": "L", "m": "M", "n": "N",
    "ng": "NG", "nx": "N", "ow": "OW", "oy": "OY", "p": "P", "pau": "",
    "pcl": "", "q": "", "r": "R", "s": "S", "sh": "SH", "t": "T",
    "tcl": "", "th": "TH", "uh": "UH", "uw": "UW", "ux": "UW", "v": "V",
    "w": "W", "y": "Y", "z": "Z", "zh": "ZH",
}

# Canonical ARPAbet -> IPA (General American)
ARPABET_TO_IPA: Dict[str, str] = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɝ",
    "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}

# Candidate IPA symbols (ordered by preference) for each ARPAbet phone when matching IPA model vocabs
ARPABET_TO_IPA_CANDIDATES: Dict[str, List[str]] = {
    "AA": ["ɑː", "ɑ", "ɒ", "a", "aː"],
    "AE": ["æ", "a"],
    "AH": ["ʌ", "ə", "ɐ", "a"],
    "AO": ["ɔː", "ɔ", "ɒ", "ɑː", "ɑ"],
    "AW": ["aʊ", "aw", "aʊ̯", "æʊ", "ɑʊ", "a"],
    "AY": ["aɪ", "aj", "aɪ̯", "ɑɪ", "a"],
    "B": ["b"],
    "CH": ["tʃ", "t͡ʃ", "ʧ", "t"],
    "D": ["d", "ɾ"],
    "DH": ["ð"],
    "EH": ["ɛ", "e", "eː"],
    "ER": ["ɝ", "ɚ", "ɹ̩", "ɜː", "ɜ", "ɜːɹ", "əɹ", "ɹ", "r"],
    "EY": ["eɪ", "ej", "eɪ̯", "eː", "e"],
    "F": ["f"],
    "G": ["ɡ", "g"],
    "HH": ["h", "ɦ"],
    "IH": ["ɪ", "ɨ", "i"],
    "IY": ["iː", "i", "ɪ"],
    "JH": ["dʒ", "d͡ʒ", "ʤ", "d"],
    "K": ["k"],
    "L": ["l", "ɫ", "l̩"],
    "M": ["m", "m̩"],
    "N": ["n", "n̩"],
    "NG": ["ŋ"],
    "OW": ["oʊ", "ow", "oʊ̯", "əʊ", "oː", "o"],
    "OY": ["ɔɪ", "oj", "ɔɪ̯", "oɪ", "ɔ"],
    "P": ["p"],
    "R": ["ɹ", "r", "ɾ", "ɻ"],
    "S": ["s"],
    "SH": ["ʃ"],
    "T": ["t", "ɾ", "ʔ"],
    "TH": ["θ"],
    "UH": ["ʊ", "u"],
    "UW": ["uː", "u", "ʊ"],
    "V": ["v"],
    "W": ["w"],
    "Y": ["j"],
    "Z": ["z"],
    "ZH": ["ʒ", "ʃ", "z"],
}

# Simple deterministic grapheme fallback for OOV words (fast, zero external downloads)
_OOV_DIGRAPHS = [
    ("tion", ["SH", "AH", "N"]),
    ("sion", ["ZH", "AH", "N"]),
    ("tch", ["CH"]),
    ("igh", ["AY"]),
    ("ing", ["IH", "NG"]),
    ("sh", ["SH"]),
    ("ch", ["CH"]),
    ("th", ["TH"]),
    ("ph", ["F"]),
    ("wh", ["W"]),
    ("ck", ["K"]),
    ("ng", ["NG"]),
    ("qu", ["K", "W"]),
    ("ee", ["IY"]),
    ("ea", ["IY"]),
    ("oo", ["UW"]),
    ("ou", ["AW"]),
    ("ow", ["OW"]),
    ("ai", ["EY"]),
    ("ay", ["EY"]),
    ("oi", ["OY"]),
    ("oy", ["OY"]),
    ("au", ["AO"]),
    ("aw", ["AO"]),
    ("er", ["ER"]),
    ("ir", ["ER"]),
    ("ur", ["ER"]),
    ("ar", ["AA", "R"]),
    ("or", ["AO", "R"]),
]

_OOV_SINGLE: Dict[str, List[str]] = {
    "a": ["AE"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH"],
    "f": ["F"], "g": ["G"], "h": ["HH"], "i": ["IH"], "j": ["JH"],
    "k": ["K"], "l": ["L"], "m": ["M"], "n": ["N"], "o": ["AA"],
    "p": ["P"], "q": ["K"], "r": ["R"], "s": ["S"], "t": ["T"],
    "u": ["AH"], "v": ["V"], "w": ["W"], "x": ["K", "S"], "y": ["Y"],
    "z": ["Z"],
}


def strip_stress(phone: str) -> str:
    """Strip numeric lexical stress (0/1/2) and whitespace from an ARPAbet phone."""
    p = phone.strip().upper()
    if p and p[-1] in ("0", "1", "2"):
        p = p[:-1]
    return p


def arpabet_to_ipa(phone: str) -> str:
    base = strip_stress(phone)
    return ARPABET_TO_IPA.get(base, base.lower())


@lru_cache(maxsize=1)
def _load_cmudict() -> Dict[str, List[List[str]]]:
    return cmudict.dict()


def _fallback_oov_g2p(word: str) -> List[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    phones: List[str] = []
    i = 0
    while i < len(w):
        matched = False
        for pat, phs in _OOV_DIGRAPHS:
            if w.startswith(pat, i):
                phones.extend(phs)
                i += len(pat)
                matched = True
                break
        if not matched:
            ch = w[i]
            # Silent trailing 'e'
            if ch == "e" and i == len(w) - 1 and len(w) > 2:
                i += 1
                continue
            phones.extend(_OOV_SINGLE.get(ch, []))
            i += 1
    return phones


def word_to_arpabet(word: str, strip_stress_digits: bool = True) -> List[str]:
    """Convert an English word into its primary ARPAbet phone sequence."""
    clean = re.sub(r"[^a-zA-Z']", "", word).lower()
    if not clean:
        return []
    cmu = _load_cmudict()
    variants = cmu.get(clean)
    if not variants and "'" in clean:
        variants = cmu.get(clean.replace("'", ""))
    if variants:
        phs = variants[0]
    else:
        phs = _fallback_oov_g2p(clean)
    if strip_stress_digits:
        return [strip_stress(p) for p in phs]
    return [p.upper() for p in phs]


def text_to_word_phones(text: str, strip_stress_digits: bool = True) -> List[tuple[str, List[str]]]:
    """Tokenize an English sentence into (word, [ARPAbet phones]) pairs."""
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    out: List[tuple[str, List[str]]] = []
    for w in words:
        phs = word_to_arpabet(w, strip_stress_digits=strip_stress_digits)
        if phs:
            out.append((w, phs))
    return out


def map_arpabet_to_vocab_id(
    phone: str,
    vocab: Dict[str, int],
    vocab_type: str = "auto",
) -> Optional[int]:
    """Map an ARPAbet phone (with or without stress) to a CTC model's vocabulary token ID.

    Supports:
      - ARPAbet with stress (e.g., AA1, AH0)
      - ARPAbet without stress (e.g., AA, AH, uppercase or lowercase)
      - TIMIT 61-phone vocabs (lowercase e.g., aa, iy, sh)
      - IPA / eSpeak vocabs (e.g., ɑ, æ, tʃ, ɹ, iː)
    """
    raw = phone.strip()
    upper = raw.upper()
    base = strip_stress(upper)
    lower = base.lower()

    if vocab_type == "auto":
        # Detect if vocab is mostly IPA or ARPAbet
        sample_keys = set(vocab.keys())
        if any(k in sample_keys for k in ("AA", "AE", "TH", "SH", "aa", "ae", "th", "sh", "AA0", "AA1")):
            vocab_type = "arpabet"
        else:
            vocab_type = "ipa"

    if vocab_type == "arpabet":
        # Exact match first (handles stressed ARPAbet like AA1)
        for cand in (raw, upper, base, lower, f"{base}0", f"{base}1", f"{base}2"):
            if cand in vocab:
                return vocab[cand]
        # Handle common merged pairs (e.g. AO -> AA in TIMIT-39, ZH -> SH fallback)
        fallbacks = {"AO": "AA", "UX": "UW", "AX": "AH", "IX": "IH"}
        fb = fallbacks.get(base)
        if fb:
            for cand in (fb, fb.lower()):
                if cand in vocab:
                    return vocab[cand]
        return None

    # IPA matching
    candidates = ARPABET_TO_IPA_CANDIDATES.get(base, [arpabet_to_ipa(base)])
    for cand in candidates:
        if cand in vocab:
            return vocab[cand]
    # Try single-character fallback for diphthongs/affricates (e.g. eɪ -> e, tʃ -> t)
    for cand in candidates:
        stripped = cand.replace("ː", "").replace("̯", "").replace("͡", "")
        if stripped in vocab:
            return vocab[stripped]
        if stripped and stripped[0] in vocab:
            return vocab[stripped[0]]
    return None


def map_arpabet_sequence_to_vocab(
    phones: Sequence[str],
    vocab: Dict[str, int],
    vocab_type: str = "auto",
) -> tuple[List[int], List[int]]:
    """Map a sequence of ARPAbet phones to token IDs.

    Returns:
        token_ids: list of mapped vocab IDs (skipping unmappable phones)
        orig_indices: corresponding indices in the input `phones` list
    """
    token_ids: List[int] = []
    orig_indices: List[int] = []
    for idx, ph in enumerate(phones):
        tid = map_arpabet_to_vocab_id(ph, vocab, vocab_type=vocab_type)
        if tid is not None:
            token_ids.append(tid)
            orig_indices.append(idx)
    return token_ids, orig_indices
