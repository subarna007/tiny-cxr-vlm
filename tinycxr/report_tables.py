"""Collect runs/*/metrics.json into markdown tables (mean ± std over seeds) and a figure.

    python -m tinycxr.report_tables --runs runs --out results
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .labeler import NAMES

COLS = [("bleu1", "BLEU-1"), ("bleu4", "BLEU-4"), ("rouge_l", "ROUGE-L"), ("meteor", "METEOR"),
        ("ce_micro_f1", "CE micro-F1"), ("ce_macro_f1", "CE macro-F1"), ("abnormal_f1", "Abnormal F1"),
        ("distinct_reports", "Distinct")]
ORDER = ["template", "retrieval", "text_only", "scratch", "pretrained"]


def _fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    return f"{np.mean(vals):.3f}" if len(vals) == 1 else f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def load(runs_dir):
    groups = defaultdict(list)
    for p in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(p.read_text())
        groups[re.sub(r"_seed\d+$", "", m["run"])].append(m)
    key = lambda g: (next((i for i, o in enumerate(ORDER) if g.startswith(o)), 99), g)
    return dict(sorted(groups.items(), key=lambda kv: key(kv[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    groups = load(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lines = ["## Main results (test split, real images)", "",
             "| Model | Seeds | LM params | " + " | ".join(c for _, c in COLS) + " |",
             "|---|---|---|" + "---|" * len(COLS)]
    for g, ms in groups.items():
        params = ms[0].get("lm_params")
        ps = f"{params / 1e6:.1f}M" if params else "–"
        cells = [_fmt([m["modes"]["real"][k] for m in ms]) for k, _ in COLS]
        lines.append(f"| {g} | {len(ms)} | {ps} | " + " | ".join(cells) + " |")

    lines += ["", "## Grounding test (does the model use the image?)", "",
              "CE micro-F1 and BLEU-4 with the correct images, another study's images, and blank images.", "",
              "| Model | CE-F1 real | CE-F1 shuffled | CE-F1 zero | BLEU-4 real | BLEU-4 shuffled | BLEU-4 zero |",
              "|---|---|---|---|---|---|---|"]
    for g, ms in groups.items():
        if "shuffled" not in ms[0]["modes"]:
            continue
        cells = [_fmt([m["modes"][mode][k] for m in ms]) for k in ("ce_micro_f1", "bleu4")
                 for mode in ("real", "shuffled", "zero")]
        lines.append(f"| {g} | " + " | ".join(cells) + " |")

    lines += ["", "## Per-finding F1 (real images)", "",
              "| Finding | Support | " + " | ".join(groups) + " |", "|---|---|" + "---|" * len(groups)]
    for k in NAMES:
        sup = next(iter(groups.values()))[0]["modes"]["real"]["per_finding"][k]["support"] if groups else 0
        cells = [_fmt([m["modes"]["real"]["per_finding"][k]["f1"] for m in ms]) for ms in groups.values()]
        lines.append(f"| {k} | {sup} | " + " | ".join(cells) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 4))
        width = 0.8 / max(len(groups), 1)
        for i, (g, ms) in enumerate(groups.items()):
            f1 = [np.mean([m["modes"]["real"]["per_finding"][k]["f1"] for m in ms]) for k in NAMES]
            ax.bar(np.arange(len(NAMES)) + i * width, f1, width, label=g)
        ax.set_xticks(np.arange(len(NAMES)) + 0.4 - width / 2)
        ax.set_xticklabels([n.replace("_", "\n") for n in NAMES], fontsize=8)
        ax.set_ylabel("F1")
        ax.set_title("Per-finding clinical F1 on the IU X-Ray test split")
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "per_finding_f1.png", dpi=160)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
