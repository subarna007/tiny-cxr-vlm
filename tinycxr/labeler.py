"""Rule-based, negation-aware extraction of findings from (generated or reference) reports.

Text-overlap metrics reward a model that always writes the most common normal
report. To measure clinical correctness we extract findings from both the
generated and the reference report and compare them (precision / recall / F1),
in the spirit of CheXpert-style "clinical efficacy" metrics, with a lightweight
labeler that runs anywhere.

Uncertain mentions ("possible", "may represent") count as positive, as in CheXpert's
U-ones convention. The labeler is checked against the human-coded `Problems`
column of IU X-Ray in `tinycxr.labeler_check`.
"""
from __future__ import annotations

import re

from .text import sentences

FINDINGS = {
    "cardiomegaly": [r"cardiomegaly",
                     r"(heart|cardiac silhouette|cardiac contours?|cardiomediastinal silhouette|heart size)"
                     r" (is |are |appears |remains )?(mildly |moderately |markedly |severely |slightly )?"
                     r"(enlarged|increased|prominent)",
                     r"enlarge(d|ment of the) (heart|cardiac silhouette)"],
    "pleural_effusion": [r"effusions?"],
    "pneumothorax": [r"pneumothora(x|ces)"],
    "consolidation": [r"consolidat\w*", r"airspace (disease|opacit\w*)", r"pneumonia", r"infiltrat\w*"],
    "edema": [r"edema", r"vascular congestion", r"pulmonary congestion"],
    "atelectasis": [r"atelecta\w*"],
    "opacity": [r"opacit\w*"],
    "nodule_mass": [r"nodul\w*", r"\bmass(es)?\b"],
    "granuloma": [r"granulom\w*"],
    "emphysema": [r"emphysema\w*", r"hyperinflat\w*", r"hyperexpan\w*", r"\bcopd\b"],
    "fracture": [r"fractur\w*"],
    "degenerative_spine": [r"degenerative", r"spondylos\w*", r"osteophyt\w*"],
}
NAMES = list(FINDINGS)

_PRE_NEG = re.compile(r"\b(no|without|not|negative for|free of|clear of|resolution of|resolved|removal of|"
                      r"no evidence of|no definite|no focal|no acute|nor)\b")
_POST_NEG = re.compile(r"\b(not (seen|identified|present|visualized|demonstrated|evident)|is absent|are absent|"
                       r"has resolved|have resolved|resolved)\b")
_BREAK = re.compile(r"\b(but|however|although|though|which|with the exception of|except)\b")
_COMPILED = {k: [re.compile(p) for p in v] for k, v in FINDINGS.items()}


def _negated(sentence: str, start: int, end: int) -> bool:
    before = sentence[:start]
    breaks = [m.end() for m in _BREAK.finditer(before)]
    if breaks:
        before = before[breaks[-1]:]
    if _PRE_NEG.search(before):
        return True
    after = sentence[end:]
    nb = _BREAK.search(after)
    if nb:
        after = after[:nb.start()]
    return bool(_POST_NEG.search(after[:40]))


def label_report(text: str) -> dict[str, int]:
    """Return {finding: 1 if positively (or uncertainly) mentioned else 0}."""
    out = dict.fromkeys(NAMES, 0)
    for s in sentences(text):
        for name, pats in _COMPILED.items():
            if out[name]:
                continue
            for p in pats:
                if any(not _negated(s, m.start(), m.end()) for m in p.finditer(s)):
                    out[name] = 1
                    break
    return out


def is_abnormal(labels: dict[str, int]) -> int:
    return int(any(labels.values()))
