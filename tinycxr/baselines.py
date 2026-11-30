"""Two non-generative reference points.

* template:  every test study gets the single most frequent training report
* retrieval: every test study gets the report of its nearest training study,
             by cosine similarity of the frozen encoder's frontal CLS token

    python -m tinycxr.baselines --data-root DATA --features features/rad-dino.pt
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from .data import load_studies, split_studies
from .metrics import all_metrics


def _save(name, test, hyps, out_root):
    run = Path(out_root) / name
    run.mkdir(parents=True, exist_ok=True)
    refs = [s.report for s in test]
    pd.DataFrame({"uid": [s.uid for s in test], "reference": refs, "generated": hyps}).to_csv(
        run / "predictions_real.csv", index=False)
    m = all_metrics(hyps, refs)
    (run / "metrics.json").write_text(json.dumps({"run": name, "variant": name.split("_")[0], "seed": 0,
                                                  "modes": {"real": m}}, indent=2))
    print(f"{name:24s} BLEU-4 {m['bleu4']:.3f} ROUGE-L {m['rouge_l']:.3f} CE micro-F1 {m['ce_micro_f1']:.3f} "
          f"macro-F1 {m['ce_macro_f1']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--features")
    ap.add_argument("--split-seed", type=int, default=1234)
    ap.add_argument("--target", default="findings_impression")
    ap.add_argument("--out-root", default="runs")
    args = ap.parse_args()

    split = split_studies(load_studies(args.data_root, target=args.target), seed=args.split_seed)
    train, test = split["train"], split["test"]

    common = Counter(s.report for s in train).most_common(1)[0][0]
    _save("template", test, [common] * len(test), args.out_root)

    if args.features:
        cache = torch.load(args.features, map_location="cpu")
        feats, enc = cache["features"], cache["encoder"].split("/")[-1]
        emb = lambda ss: F.normalize(torch.stack([feats[s.frontal][0].float() for s in ss]), dim=-1)
        nn_idx = (emb(test) @ emb(train).T).argmax(1).tolist()
        _save(f"retrieval_{enc}", test, [train[j].report for j in nn_idx], args.out_root)


if __name__ == "__main__":
    main()
