"""How well does the rule-based labeler agree with the human-coded `Problems` field?

IU X-Ray reports were manually coded with MeSH-style problem terms. We map those
terms onto our findings and report per-finding precision / recall of the
labeler on ALL reports (not only test), so readers can judge how much the
clinical-efficacy numbers can be trusted.

    python -m tinycxr.labeler_check --data-root DATA
"""
import argparse
import json
from pathlib import Path

from .data import load_studies
from .labeler import NAMES, label_report

PROBLEM_MAP = {
    "cardiomegaly": ["cardiomegaly"],
    "pleural_effusion": ["pleural effusion"],
    "pneumothorax": ["pneumothorax"],
    "consolidation": ["consolidation", "airspace disease", "pneumonia", "infiltrate"],
    "edema": ["edema", "congestion"],
    "atelectasis": ["atelectasis"],
    "opacity": ["opacity"],
    "nodule_mass": ["nodule", "mass"],
    "granuloma": ["granuloma"],
    "emphysema": ["emphysema", "hyperdistention", "hyperinflation"],
    "fracture": ["fracture"],
    "degenerative_spine": ["spondylosis", "osteophyte", "degenerative"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results/labeler_check.json")
    args = ap.parse_args()

    studies = load_studies(args.data_root)
    rows = {}
    for k in NAMES:
        tp = fp = fn = 0
        for s in studies:
            gold = int(any(t in s.problems.lower() for t in PROBLEM_MAP[k]))
            pred = label_report(s.report)[k]
            tp += pred and gold
            fp += pred and not gold
            fn += gold and not pred
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        rows[k] = {"precision": round(p, 3), "recall": round(r, 3),
                   "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "gold_positives": tp + fn}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"{'finding':20s} {'P':>6s} {'R':>6s} {'F1':>6s} {'n':>6s}")
    for k, v in rows.items():
        print(f"{k:20s} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f} {v['gold_positives']:6d}")


if __name__ == "__main__":
    main()
