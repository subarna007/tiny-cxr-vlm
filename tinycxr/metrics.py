"""Natural-language-generation and clinical-efficacy metrics.

BLEU-1..4 are corpus-level with a corpus brevity penalty (as in the COCO caption
toolkit commonly used for IU X-Ray); ROUGE-L is the mean sentence-level LCS
F-measure with beta = 1.2. METEOR is reported when NLTK + WordNet are available.
All metrics use whitespace tokens of the normalised text.
"""
from __future__ import annotations

import math
from collections import Counter

from .labeler import NAMES, is_abnormal, label_report


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def corpus_bleu(hyps, refs, max_n=4):
    match, total = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        h, r = h.split(), r.split()
        hyp_len += len(h)
        ref_len += len(r)
        for n in range(1, max_n + 1):
            hc, rc = _ngrams(h, n), _ngrams(r, n)
            match[n - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            total[n - 1] += max(len(h) - n + 1, 0)
    if hyp_len == 0:
        return {f"bleu{n}": 0.0 for n in range(1, max_n + 1)}
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    out, log_sum = {}, 0.0
    for n in range(1, max_n + 1):
        p = match[n - 1] / total[n - 1] if total[n - 1] else 0.0
        log_sum += math.log(p) if p > 0 else -1e9
        out[f"bleu{n}"] = bp * math.exp(log_sum / n) if log_sum > -1e8 else 0.0
    return out


def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyps, refs, beta=1.2):
    scores = []
    for h, r in zip(hyps, refs):
        h, r = h.split(), r.split()
        if not h or not r:
            scores.append(0.0)
            continue
        lcs = _lcs(h, r)
        p, rec = lcs / len(h), lcs / len(r)
        scores.append(0.0 if lcs == 0 else (1 + beta ** 2) * p * rec / (rec + beta ** 2 * p))
    return sum(scores) / max(len(scores), 1)


def meteor(hyps, refs):
    try:
        from nltk.translate.meteor_score import meteor_score

        return sum(meteor_score([r.split()], h.split()) for h, r in zip(hyps, refs)) / max(len(hyps), 1)
    except Exception:  # NLTK or WordNet not available
        return None


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def clinical_efficacy(hyps, refs):
    """Per-finding P/R/F1 of labels extracted from generated vs reference reports."""
    H = [label_report(h) for h in hyps]
    R = [label_report(r) for r in refs]
    per, TP, FP, FN, macro = {}, 0, 0, 0, []
    for k in NAMES:
        tp = sum(h[k] and r[k] for h, r in zip(H, R))
        fp = sum(h[k] and not r[k] for h, r in zip(H, R))
        fn = sum(r[k] and not h[k] for h, r in zip(H, R))
        p, rec, f = _prf(tp, fp, fn)
        per[k] = {"precision": p, "recall": rec, "f1": f, "support": tp + fn, "predicted": tp + fp}
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        if tp + fn:
            macro.append(f)
    mp, mr, mf = _prf(TP, FP, FN)
    ha, ra = [is_abnormal(h) for h in H], [is_abnormal(r) for r in R]
    atp = sum(a and b for a, b in zip(ha, ra))
    ap, ar, af = _prf(atp, sum(a and not b for a, b in zip(ha, ra)), sum(b and not a for a, b in zip(ha, ra)))
    return {
        "ce_micro_precision": mp, "ce_micro_recall": mr, "ce_micro_f1": mf,
        "ce_macro_f1": sum(macro) / max(len(macro), 1),
        "abnormal_precision": ap, "abnormal_recall": ar, "abnormal_f1": af,
        "per_finding": per,
    }


def all_metrics(hyps, refs):
    out = corpus_bleu(hyps, refs)
    out["rouge_l"] = rouge_l(hyps, refs)
    out["meteor"] = meteor(hyps, refs)
    out.update(clinical_efficacy(hyps, refs))
    out["distinct_reports"] = len(set(hyps)) / max(len(hyps), 1)  # 1.0 = every report different
    out["mean_length"] = sum(len(h.split()) for h in hyps) / max(len(hyps), 1)
    out["n"] = len(hyps)
    return out
