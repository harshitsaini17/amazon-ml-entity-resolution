"""Indic scripts -> Latin, dependency-free, plus a consonant skeleton for fuzzy compare.

About a quarter of India's S2 names are written in an Indic script (Devanagari, Telugu,
Kannada, Tamil, Bengali, Gujarati, Malayalam, Oriya, Gurmukhi) while S1 is always Latin.
String features comparing the two are noise, and that one gap holds ~40% of Stage 3's
errors on India val.

Unicode lays the nine Indic blocks out in parallel (they all descend from ISCII): the
same offset inside each 0x80-wide block is the same letter. So one Devanagari table,
indexed by offset, transliterates every script. It is approximate -- Tamil has no
voiced stops, and schwa deletion is only applied word-finally -- which is why the
comparison runs on `skeleton`: consonants only, aspiration and doubling collapsed.
"प्राइवेट लिमिटेड" and "private limited" both skeletonize to "prvt lmtd".
"""
from __future__ import annotations

import re
from functools import lru_cache

# Indic block starts: Devanagari .. Malayalam.
_BLOCKS = (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00)

_VOWELS = {0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ii", 0x09: "u", 0x0A: "uu",
           0x0B: "ri", 0x0C: "li", 0x0D: "e", 0x0E: "e", 0x0F: "e", 0x10: "ai",
           0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au", 0x60: "rri", 0x61: "lli"}
_CONSONANTS = {
    0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "n",
    0x1A: "ch", 0x1B: "chh", 0x1C: "j", 0x1D: "jh", 0x1E: "n",
    0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n",
    0x24: "t", 0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n",
    0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m",
    0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "l", 0x35: "v",
    0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h",
    # Nukta forms (Devanagari 58-5F; Bengali/Oriya reuse 5C-5F for rr/rh/yy).
    0x58: "q", 0x59: "kh", 0x5A: "g", 0x5B: "z", 0x5C: "r", 0x5D: "rh", 0x5E: "f",
    0x5F: "y", 0x71: "w",
}
_SIGNS = {0x3E: "aa", 0x3F: "i", 0x40: "ii", 0x41: "u", 0x42: "uu", 0x43: "ri",
          0x44: "rri", 0x45: "e", 0x46: "e", 0x47: "e", 0x48: "ai", 0x49: "o",
          0x4A: "o", 0x4B: "o", 0x4C: "au", 0x57: "au", 0x62: "li", 0x63: "lli"}
_VIRAMA = 0x4D
# Anusvara/candrabindu nasalize; visarga is a breath. Gurmukhi tippi (70) nasalizes.
_MODIFIERS = {0x01: "n", 0x02: "n", 0x03: "h", 0x70: "n"}
# Malayalam chillu letters: a consonant with no vowel at all.
_CHILLU = {0x7A: "n", 0x7B: "n", 0x7C: "r", 0x7D: "l", 0x7E: "l", 0x7F: "k"}


def _classify(ch: str) -> tuple[str, int] | None:
    cp = ord(ch)
    for base in _BLOCKS:
        if base <= cp < base + 0x80:
            return ("indic", cp - base)
    return None


def transliterate(text: str | None) -> str:
    """Latin rendering of any Indic characters in `text`; everything else is kept."""
    if not text:
        return ""
    if text.isascii():
        return text
    # Malayalam doubled rra (റ്റ) is pronounced "tt", not "rr".
    text = text.replace("\u0d31\u0d4d\u0d31", "\u0d1f\u0d4d\u0d1f")
    out: list[str] = []
    pending_a = False     # a consonant was emitted and still owns its inherent 'a'
    for ch in text:
        c = _classify(ch)
        if c is None:
            if pending_a:
                # Word-final schwa is silent in the languages that dominate this data.
                pending_a = False if not ch.isalnum() else (out.append("a") or False)
            if ch in "‌‍":      # zero-width joiners carry no sound
                continue
            out.append(ch)
            continue
        off = c[1]
        if off in _SIGNS:
            out.append(_SIGNS[off])
            pending_a = False
        elif off == _VIRAMA:
            pending_a = False
        elif off in _CONSONANTS:
            if pending_a:
                out.append("a")
            out.append(_CONSONANTS[off])
            pending_a = True
        elif off in _VOWELS:
            if pending_a:
                out.append("a")
            out.append(_VOWELS[off])
            pending_a = False
        elif off in _MODIFIERS:
            if pending_a:
                out.append("a")
            out.append(_MODIFIERS[off])
            pending_a = False
        elif off in _CHILLU:
            if pending_a:
                out.append("a")
            out.append(_CHILLU[off])
            pending_a = False
        elif 0x66 <= off <= 0x6F:          # native digits
            if pending_a:
                out.append("a")
            out.append(str(off - 0x66))
            pending_a = False
        # nukta (3C), avagraha (3D), addak (71 in Gurmukhi) and the rest are dropped.
    return "".join(out)


_ASPIRATES = re.compile(r"(?<=[kgcjtdpb])h")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_VOWEL_RUN = re.compile(r"[aeiouy]+")
_DOUBLE = re.compile(r"([a-z])\1+")
_SPACES = re.compile(r"\s+")
_SOFT_C = re.compile(r"c(?=[eiy])")
# Order matters: digraphs first, then single letters. Voicing is collapsed (d->t, g->k,
# b->p) because Tamil script does not mark it, and b/v/w merge because Bengali and
# Oriya write both with one letter.
_SUBS = (("ph", "f"), ("sh", "s"), ("ch", "c"), ("w", "v"), ("z", "j"), ("q", "k"),
         ("x", "ks"), ("c", "k"), ("d", "t"), ("g", "k"), ("v", "p"), ("b", "p"))


def skeleton(text: str | None) -> str:
    """Consonant skeleton of a Latin (or transliterated) string, per word.

    A word's first letter is kept even when it is a vowel ("infra" -> "infr"), so
    vowel-initial words don't all collapse to nothing.

    Every step works within a whitespace-separated word (none of the rewrites match a
    space), so the skeleton of a string is the skeletons of its words joined. Words
    repeat heavily ("pvt", "road", city names), so each distinct word is computed once:
    ~4x faster over 1.8M test strings, identical output (tests/test_translit.py).
    """
    if not text:
        return _skeleton_text(text)
    return " ".join(filter(None, map(_skeleton_word, text.split())))


# Bounded: one per worker process, and the distinct-word vocabulary of a split fits.
@lru_cache(maxsize=1 << 18)
def _skeleton_word(word: str) -> str:
    return _skeleton_text(word)


def _skeleton_text(text: str | None) -> str:
    """The skeleton computed directly over the whole string (reference form)."""
    s = transliterate(text).lower()
    s = _NON_ALNUM.sub(" ", s)
    s = _SOFT_C.sub("s", s)
    for a, b in _SUBS:
        s = s.replace(a, b)
    s = _ASPIRATES.sub("", s)
    words = []
    for w in s.split():
        head, tail = w[0], _VOWEL_RUN.sub("", w[1:])
        words.append(_DOUBLE.sub(r"\1", head + tail))
    return _SPACES.sub(" ", " ".join(words)).strip()
