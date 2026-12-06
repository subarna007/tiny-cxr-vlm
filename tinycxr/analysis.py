"""Bootstrap confidence intervals, paired comparisons, figures and examples for the write-up.

Reads runs/*/predictions_*.csv and log.csv and writes results/stats.json,
results/examples.md and results/fig_*.png.

    python -m tinycxr.analysis --runs runs --out results
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .labeler import NAMES, is_abnormal, label_report

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"template": "#b9b7b0", "retrieval": "#8f8c84", "text_only": "#eb6834",
          "scratch": "#2a78d6", "pretrained": "#1baf7a", "pretrained2stage": "#8a5cd0"}
LABELS = {"template": "Template (most common report)", "retrieval": "Nearest-image retrieval",
          "text_only": "Text-only TinyGPT", "scratch": "TinyGPT + RAD-DINO",
          "pretrained": "SmolLM2-135M, one-stage", "pretrained2stage": "SmolLM2-135M, two-stage"}
ORDER = ["template", "retrieval", "text_only", "scratch", "pretrained", "pretrained2stage"]


def family(run_name: str) -> str:
    return next(f for f in sorted(ORDER, key=len, reverse=True) if run_name.startswith(f))


# ------------------------------------------------------------ per-report statistics
def _ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def report_stats(hyps, refs):
    """Per-report sufficient statistics so corpus metrics can be bootstrapped cheaply."""
    bleu = np.zeros((len(hyps), 10))  # match1..4, total1..4, hyp_len, ref_len
    ce = np.zeros((len(hyps), len(NAMES), 3))  # tp, fp, fn
    ab = np.zeros((len(hyps), 3))
    for i, (h, r) in enumerate(zip(hyps, refs)):
        h_t, r_t = str(h).split(), str(r).split()
        for n in range(1, 5):
            hc, rc = _ngrams(h_t, n), _ngrams(r_t, n)
            bleu[i, n - 1] = sum(min(c, rc[g]) for g, c in hc.items())
            bleu[i, 3 + n] = max(len(h_t) - n + 1, 0)
        bleu[i, 8], bleu[i, 9] = len(h_t), len(r_t)
        hl, rl = label_report(str(h)), label_report(str(r))
        for k, name in enumerate(NAMES):
            ce[i, k] = (hl[name] and rl[name], hl[name] and not rl[name], rl[name] and not hl[name])
        a, b = is_abnormal(hl), is_abnormal(rl)
        ab[i] = (a and b, a and not b, b and not a)
    return bleu, ce, ab


def bleu4_from(s):
    m, t = s[:4], s[4:8]
    if s[8] == 0 or np.any(m == 0):
        return 0.0
    bp = 1.0 if s[8] > s[9] else math.exp(1 - s[9] / s[8])
    return bp * math.exp(np.mean(np.log(m / t)))


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def metrics_from(bleu, ce, ab):
    s = ce.sum(0)
    tp, fp, fn = s[:, 0].sum(), s[:, 1].sum(), s[:, 2].sum()
    macro = [f1(*s[k]) for k in range(len(NAMES)) if s[k, 0] + s[k, 2] > 0]
    a = ab.sum(0)
    return {"bleu4": bleu4_from(bleu.sum(0)), "ce_micro_f1": f1(tp, fp, fn),
            "ce_macro_f1": float(np.mean(macro)) if macro else 0.0, "abnormal_f1": f1(*a)}


def bootstrap(stats, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = stats[0].shape[0]
    point = metrics_from(*stats)
    draws = defaultdict(list)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for k, v in metrics_from(*(s[idx] for s in stats)).items():
            draws[k].append(v)
    return {k: {"value": point[k], "lo": float(np.percentile(draws[k], 2.5)),
                "hi": float(np.percentile(draws[k], 97.5))} for k in point}


def paired(stats_a, stats_b, key, n_boot=2000, seed=0):
    """Bootstrap the difference a - b on the same resampled test studies."""
    rng = np.random.default_rng(seed)
    n = stats_a[0].shape[0]
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(metrics_from(*(s[idx] for s in stats_a))[key] - metrics_from(*(s[idx] for s in stats_b))[key])
    d = metrics_from(*stats_a)[key] - metrics_from(*stats_b)[key]
    diffs = np.array(diffs)
    return {"diff": d, "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
            "p_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))}


# ------------------------------------------------------------------------- figures
def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figures(summary, per_finding, curves, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = [f for f in ORDER if f in summary]
    # 1. language overlap vs clinical correctness
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURFACE, sharey=True)
    for ax, key, title in zip(axes, ("bleu4", "ce_micro_f1"), ("BLEU-4 (text overlap)", "Clinical micro-F1 (findings)")):
        _style(ax)
        vals = [summary[f][key]["mean"] for f in fams]
        errs = [summary[f][key]["std"] for f in fams]
        ax.barh([LABELS[f] for f in fams], vals, xerr=errs, color=[COLORS[f] for f in fams], height=0.6,
                error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
        for y, (v, e) in enumerate(zip(vals, errs)):
            ax.text(v + e + max(vals) * 0.03, y, f"{v:.3f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, max(v + e for v, e in zip(vals, errs)) * 1.25 + 1e-6)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    axes[0].tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_bleu_vs_clinical.png", dpi=200)
    plt.close(fig)

    # 2. grounding test
    img_fams = [f for f in ("scratch", "pretrained", "pretrained2stage") if f in summary and "shuffled" in summary[f]["modes"]]
    if img_fams:
        fig, ax = plt.subplots(figsize=(7.5, 3.0), facecolor=SURFACE)
        _style(ax)
        modes, shades = ("real", "shuffled", "zero"), (1.0, 0.55, 0.25)
        h = 0.26
        for i, f in enumerate(img_fams):
            for j, (m, a) in enumerate(zip(modes, shades)):
                v = summary[f]["modes"][m]["ce_micro_f1"]["mean"]
                y = i - (j - 1) * h
                ax.barh(y, v, height=h * 0.92, color=COLORS[f], alpha=a)
                ax.text(v + 0.005, y, f"{m}: {v:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, 1.2 * max(summary[f]["modes"]["real"]["ce_micro_f1"]["mean"] for f in img_fams) + 1e-6)
        if "text_only" in summary:
            ax.axvline(summary["text_only"]["ce_micro_f1"]["mean"], color=COLORS["text_only"], ls="--", lw=1)
        ax.set_yticks(range(len(img_fams)))
        ax.set_yticklabels([LABELS[f] for f in img_fams], color=INK)
        ax.set_xlabel("Clinical micro-F1 (dashed line: text-only model)", color=MUTED, fontsize=9)
        ax.set_title("Grounding test: correct, another patient's, or blank images", loc="left",
                     fontsize=10.5, color=INK, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out / "fig_grounding.png", dpi=200)
        plt.close(fig)

    # 3. per-finding F1
    show = [f for f in ("retrieval", "scratch", "pretrained", "pretrained2stage") if f in per_finding]
    support = per_finding[show[0]]["support"] if show else {}
    names = sorted(NAMES, key=lambda k: -support.get(k, 0))
    fig, ax = plt.subplots(figsize=(11, 3.8), facecolor=SURFACE)
    _style(ax)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    w = 0.8 / max(len(show), 1)
    for i, f in enumerate(show):
        ax.bar(np.arange(len(names)) + (i - (len(show) - 1) / 2) * w, [per_finding[f]["f1"][k] for k in names], w,
               color=COLORS[f], label=LABELS[f])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{k.replace('_', chr(10))}\n(n={support.get(k, 0)})" for k in names], fontsize=7.5, color=INK)
    ax.set_ylabel("F1", color=MUTED)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Per-finding F1 on the test set (mean over seeds)", loc="left", fontsize=10.5, color=INK,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_per_finding.png", dpi=200)
    plt.close(fig)

    # 4. validation curves
    fig, ax = plt.subplots(figsize=(7.5, 3.0), facecolor=SURFACE)
    _style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    for f, logs in curves.items():
        for k, lg in enumerate(logs):
            ax.plot(lg["epoch"], lg["val_loss"], color=COLORS[f], lw=1.3, alpha=0.9,
                    label=LABELS[f] if k == 0 else None)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Validation loss (per token)", color=MUTED)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Validation loss; each seed is one line", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_curves.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = sorted(p for p in Path(args.runs).iterdir() if (p / "predictions_real.csv").exists())
    by_fam = defaultdict(list)
    for r in runs:
        by_fam[family(r.name)].append(r)

    summary, per_finding, curves, seed0_stats, preds0 = {}, {}, {}, {}, {}
    for f in ORDER:
        if f not in by_fam:
            continue
        modes = defaultdict(lambda: defaultdict(list))
        pf = defaultdict(list)
        support = {}
        for r in by_fam[f]:
            for mode in ("real", "shuffled", "zero"):
                p = r / f"predictions_{mode}.csv"
                if not p.exists():
                    continue
                df = pd.read_csv(p).fillna("")
                st = report_stats(df.generated.tolist(), df.reference.tolist())
                for k, v in metrics_from(*st).items():
                    modes[mode][k].append(v)
                if mode == "real":
                    s = st[1].sum(0)
                    for j, name in enumerate(NAMES):
                        pf[name].append(f1(*s[j]))
                        support[name] = int(s[j, 0] + s[j, 2])
                    if r.name.endswith("seed0") or f in ("template", "retrieval"):
                        seed0_stats[f] = st
                        preds0[f] = df
            if (r / "log.csv").exists():
                curves.setdefault(f, []).append(pd.read_csv(r / "log.csv"))
        summary[f] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n_seeds": len(v)}
                      for k, v in modes["real"].items()}
        summary[f]["modes"] = {m: {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in d.items()}
                               for m, d in modes.items()}
        per_finding[f] = {"f1": {k: float(np.mean(v)) for k, v in pf.items()}, "support": support}

    stats = {"summary": summary, "per_finding": per_finding,
             "bootstrap_seed0": {f: bootstrap(s, args.n_boot) for f, s in seed0_stats.items()}, "paired_seed0": {}}
    pairs = [("pretrained", "scratch"), ("scratch", "text_only"), ("pretrained", "text_only"),
             ("scratch", "retrieval"), ("pretrained", "retrieval"),
             ("pretrained2stage", "pretrained"), ("pretrained2stage", "scratch"), ("pretrained2stage", "text_only")]
    for a, b in pairs:
        if a in seed0_stats and b in seed0_stats:
            stats["paired_seed0"][f"{a}_minus_{b}"] = {k: paired(seed0_stats[a], seed0_stats[b], k, args.n_boot)
                                                       for k in ("bleu4", "ce_micro_f1", "abnormal_f1")}
    # grounding: real vs shuffled on identical studies, seed 0
    for f in ("scratch", "pretrained", "pretrained2stage"):
        r0 = next((r for r in by_fam.get(f, []) if r.name.endswith("seed0")), None)
        if r0 and (r0 / "predictions_shuffled.csv").exists():
            dr, ds = (pd.read_csv(r0 / f"predictions_{m}.csv").fillna("") for m in ("real", "shuffled"))
            sr = report_stats(dr.generated.tolist(), dr.reference.tolist())
            ss = report_stats(ds.generated.tolist(), ds.reference.tolist())
            stats["paired_seed0"][f"{f}_real_minus_shuffled"] = {
                k: paired(sr, ss, k, args.n_boot) for k in ("bleu4", "ce_micro_f1", "abnormal_f1")}
            stats.setdefault("changed_by_shuffle", {})[f] = float((dr.generated != ds.generated).mean())
    (out / "stats.json").write_text(json.dumps(stats, indent=2))

    figures(summary, per_finding, curves, out)

    # qualitative examples: abnormal references, seed-0 outputs side by side
    if "scratch" in preds0 and "pretrained" in preds0:
        ref = preds0["pretrained"]
        lab = [label_report(t) for t in ref.reference]
        idx = [i for i, l in enumerate(lab) if sum(l.values()) >= 2][:200]
        rng = np.random.default_rng(1)
        pick = sorted(rng.choice(idx, size=min(5, len(idx)), replace=False).tolist()) if idx else []
        lines = ["# Example reports (seed 0, test split)", ""]
        for i in pick:
            lines += [f"## Study {ref.uid[i]}", "", f"**Reference:** {ref.reference[i]}", ""]
            for f in ("text_only", "retrieval", "scratch", "pretrained"):
                if f in preds0:
                    lines += [f"**{LABELS[f]}:** {preds0[f].generated[i]}", ""]
        (out / "examples.md").write_text("\n".join(lines))
    print(json.dumps({f: {k: round(v["mean"], 3) for k, v in s.items() if k != "modes"} for f, s in summary.items()},
                     indent=1))


if __name__ == "__main__":
    main()
