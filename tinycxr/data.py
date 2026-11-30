"""IU X-Ray (Open-I, Indiana University) loading, cleaning and splitting.

Expected files (as distributed in the public Kaggle mirror of Open-I):
    indiana_reports.csv      uid, MeSH, Problems, image, indication, comparison, findings, impression
    indiana_projections.csv  uid, filename, projection (Frontal / Lateral)
    images/.../<filename>    PNG images

The loader searches `root` recursively, so the exact folder layout does not matter.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from .text import clean_report


@dataclass
class Study:
    uid: str
    frontal: str
    lateral: Optional[str]
    report: str
    findings: str = ""
    impression: str = ""
    problems: str = ""
    extra: dict = field(default_factory=dict)


def _find(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def find_image_dir(root: Path, example_filename: str) -> Path:
    hits = sorted(root.rglob(example_filename))
    if not hits:
        raise FileNotFoundError(f"image {example_filename} not found under {root}")
    return hits[0].parent


def load_studies(root: str | Path, target: str = "findings_impression", min_words: int = 3) -> list[Study]:
    """One Study per report that has at least one frontal image and a usable target text.

    target: "findings" | "impression" | "findings_impression"
    """
    root = Path(root)
    reports = pd.read_csv(_find(root, "indiana_reports.csv"))
    proj = pd.read_csv(_find(root, "indiana_projections.csv"))
    reports["uid"] = reports["uid"].astype(str)
    proj["uid"] = proj["uid"].astype(str)
    proj["projection"] = proj["projection"].astype(str).str.lower()

    views = {}
    for uid, g in proj.groupby("uid"):
        fr = sorted(g.loc[g.projection.str.startswith("front"), "filename"])
        la = sorted(g.loc[g.projection.str.startswith("lat"), "filename"])
        if fr:
            views[uid] = (fr[0], la[0] if la else None)

    studies = []
    for r in reports.itertuples(index=False):
        uid = str(r.uid)
        if uid not in views:
            continue
        fnd = clean_report(getattr(r, "findings", ""))
        imp = clean_report(getattr(r, "impression", ""))
        if target == "findings":
            rep = fnd
        elif target == "impression":
            rep = imp
        else:
            if not fnd:  # keep the standard setting: studies need a findings section
                continue
            rep = fnd if (not imp or imp in fnd) else f"{fnd} {imp}"
        if len(rep.split()) < min_words:
            continue
        fr, la = views[uid]
        probs = getattr(r, "Problems", "")
        studies.append(Study(uid, fr, la, rep, fnd, imp, probs if isinstance(probs, str) else ""))
    return studies


def split_studies(studies: list[Study], seed: int = 1234, ratios=(0.7, 0.1, 0.2)):
    """Random report-level 70/10/20 split (IU X-Ray has no official split).

    The split seed is fixed independently of the training seed so that every
    model and every training seed is evaluated on exactly the same test set.
    """
    uids = sorted({s.uid for s in studies}, key=lambda u: (len(u), u))
    random.Random(seed).shuffle(uids)
    n = len(uids)
    n_tr, n_va = int(ratios[0] * n), int(ratios[1] * n)
    part = {u: "train" for u in uids[:n_tr]}
    part.update({u: "val" for u in uids[n_tr:n_tr + n_va]})
    part.update({u: "test" for u in uids[n_tr + n_va:]})
    out = {"train": [], "val": [], "test": []}
    for s in studies:
        out[part[s.uid]].append(s)
    return out


def save_split(split: dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({k: [s.uid for s in v] for k, v in split.items()}, f)


def studies_to_frame(studies: list[Study]) -> pd.DataFrame:
    return pd.DataFrame([asdict(s) for s in studies])
