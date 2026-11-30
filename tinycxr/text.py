"""Report text normalisation shared by every model and metric.

All models are scored on the same normalised text, so a pretrained LM with its
own tokenizer and the from-scratch LM with our BPE are compared on equal terms.
"""
import re

_DECIMAL = re.compile(r"(\d)\.(\d)")
_LIST_NUM = re.compile(r"(^|\s)\d+\s*[.)]\s")
_MASK = re.compile(r"\bx{2,}\b")
_KEEP = re.compile(r"[^a-z0-9.,;:/\-\s]")
_PUNCT = re.compile(r"\s*([.,;:])\s*")
_REPEAT_PUNCT = re.compile(r"([.,;:])(\s+[.,;:])+")
_SPACE = re.compile(r"\s+")


def clean_report(text) -> str:
    """Lower-case, drop de-identification masks ("XXXX") and list numbering,
    space-separate punctuation so whitespace tokenisation is well defined."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = _MASK.sub(" ", t)
    t = _LIST_NUM.sub(" ", " " + t)
    t = _DECIMAL.sub(r"\1qdotq\2", t)  # protect decimals such as "2.5 cm"
    t = _KEEP.sub(" ", t)
    t = _PUNCT.sub(r" \1 ", t)
    t = _REPEAT_PUNCT.sub(r"\1", t)
    t = t.replace("qdotq", ".")
    t = _SPACE.sub(" ", t).strip()
    # a report must not start with punctuation left over from removed masks
    t = re.sub(r"^[.,;:]\s*", "", t)
    return t


def sentences(text: str):
    """Split a cleaned report into sentences (on '.' and ';')."""
    parts = re.split(r"\s[.;]\s?|\s[.;]$", " " + text + " ")
    return [p.strip() for p in parts if p.strip()]
