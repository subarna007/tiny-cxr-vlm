"""Generate reports for the test split and score them, with image ablations.

The grounding test re-runs generation with each study's images replaced by
another study's images ('shuffled') or by blank features ('zero'). A model that
truly reads the image should lose clinical accuracy under both; a model that
only learned the report prior will not change.
"""
from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import ReportDataset, make_collate
from .metrics import all_metrics


@torch.no_grad()
def generate_reports(model, studies, tok, feats, image_mode="real", batch_size=64, max_new_tokens=120,
                     no_repeat_ngram=3, device="cuda"):
    model.eval()
    ds = ReportDataset(studies, tok, feats, image_mode=image_mode)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tok.pad_id))
    hyps = [None] * len(studies)
    for b in dl:
        f = b["feats"].to(device) if "feats" in b else None
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            out = model.generate(f, tok.bos_id, tok.eos_id, max_new_tokens, no_repeat_ngram, tok.pad_id,
                                 batch_size=len(b["idx"]))
        for i, seq in zip(b["idx"].tolist(), out):
            hyps[i] = tok.decode(seq)
    return hyps


def evaluate(model, studies, tok, feats, out_dir, modes=("real", "shuffled", "zero"), **kw):
    refs = [s.report for s in studies]
    results = {}
    for mode in modes:
        hyps = generate_reports(model, studies, tok, feats, image_mode=mode, **kw)
        pd.DataFrame({"uid": [s.uid for s in studies], "reference": refs, "generated": hyps}).to_csv(
            f"{out_dir}/predictions_{mode}.csv", index=False)
        results[mode] = all_metrics(hyps, refs)
        m = results[mode]
        print(f"[{mode:8s}] BLEU-4 {m['bleu4']:.3f}  ROUGE-L {m['rouge_l']:.3f}  "
              f"CE micro-F1 {m['ce_micro_f1']:.3f}  macro-F1 {m['ce_macro_f1']:.3f}  "
              f"abnormal-F1 {m['abnormal_f1']:.3f}  distinct {m['distinct_reports']:.2f}")
    return results
