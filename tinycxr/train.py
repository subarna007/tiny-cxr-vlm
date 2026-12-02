"""Train one report generator and evaluate it on the held-out test split.

    python -m tinycxr.train --variant scratch    --features features/rad-dino.pt --data-root DATA --seed 0
    python -m tinycxr.train --variant pretrained --features features/rad-dino.pt --data-root DATA --seed 0
    python -m tinycxr.train --variant text_only  --data-root DATA --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .bpe import BPETokenizer
from .data import load_studies, save_split, split_studies
from .dataset import HFTokenizer, ReportDataset, make_collate
from .evaluate import evaluate
from .models import ReportGenerator, count_params

DEFAULTS = {  # per-variant defaults; any of them can be overridden on the command line
    "scratch": dict(lr=5e-4, lr_proj=5e-4, epochs=60, batch_size=32),
    "text_only": dict(lr=5e-4, lr_proj=5e-4, epochs=60, batch_size=32),
    "pretrained": dict(lr=5e-5, lr_proj=1e-3, epochs=15, batch_size=16),
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(DEFAULTS))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--features", help="cache from tinycxr.features (not needed for text_only)")
    ap.add_argument("--out", help="run directory (default runs/<variant>_<encoder>_seed<seed>)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=1234)
    ap.add_argument("--target", default="findings_impression", choices=["findings", "impression", "findings_impression"])
    ap.add_argument("--lm-name", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-text-len", type=int, default=160)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--lr-proj", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    ap.add_argument("--patience", type=int, default=8, help="early stopping on validation loss")
    ap.add_argument("--stage1-epochs", type=int, default=0,
                    help="two-stage training: for the first N epochs only the projector is trained "
                         "(language model frozen), then everything is trained together")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--no-repeat-ngram", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    for k, v in DEFAULTS[args.variant].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.variant != "text_only" and not args.features:
        ap.error("--features is required for image-conditioned variants")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def param_groups(model, args):
    decay, no_decay, proj = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("projector."):
            proj.append(p)
        elif p.ndim >= 2 and "embed" not in n and ".tok." not in n and ".pos." not in n:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
        {"params": proj, "lr": args.lr_proj, "weight_decay": args.weight_decay, "is_proj": True},
    ]
    return [g for g in groups if g["params"]]


@torch.no_grad()
def val_loss(model, dl, device):
    model.eval()
    tot, n = 0.0, 0
    for b in dl:
        f = b["feats"].to(device) if "feats" in b else None
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            loss = model(f, b["ids"].to(device), b["attn"].to(device))
        tot += loss.item() * len(b["idx"])
        n += len(b["idx"])
    return tot / max(n, 1)


def main():
    args = parse()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feats, enc_name, feat_dim, tpv = None, "none", None, 50
    if args.variant != "text_only":
        cache = torch.load(args.features, map_location="cpu")
        feats, enc_name, feat_dim = cache["features"], cache["encoder"], cache["dim"]
        tpv = 1 + cache["pool"] ** 2
    tag = args.variant if args.variant == "text_only" else f"{args.variant}_{enc_name.split('/')[-1]}"
    run = Path(args.out or f"runs/{tag}_seed{args.seed}")
    run.mkdir(parents=True, exist_ok=True)

    studies = load_studies(args.data_root, target=args.target)
    split = split_studies(studies, seed=args.split_seed)
    save_split(split, run / "split.json")
    print({k: len(v) for k, v in split.items()})

    if args.variant == "pretrained":
        tok = HFTokenizer(args.lm_name)
    else:
        tok = BPETokenizer.train([s.report for s in split["train"]], vocab_size=args.vocab_size)
        tok.save(run / "tokenizer.json")

    model = ReportGenerator(args.variant, vocab_size=len(tok), feat_dim=feat_dim, tokens_per_view=tpv,
                            lm_name=args.lm_name, d_model=args.d_model, n_layer=args.layers, n_head=args.heads,
                            max_len=2 * tpv + args.max_text_len + 8, dropout=args.dropout).to(device)
    n_lm, n_proj = count_params(model.lm), count_params(model.projector) if model.projector else 0
    print(f"LM params {n_lm / 1e6:.1f}M, projector params {n_proj / 1e6:.2f}M, vocab {len(tok)}")

    collate = make_collate(tok.pad_id)
    tr = DataLoader(ReportDataset(split["train"], tok, feats, args.max_text_len), batch_size=args.batch_size,
                    shuffle=True, collate_fn=collate, num_workers=args.workers, drop_last=True)
    va = DataLoader(ReportDataset(split["val"], tok, feats, args.max_text_len), batch_size=64,
                    collate_fn=collate, num_workers=args.workers)

    opt = torch.optim.AdamW(param_groups(model, args), betas=(0.9, 0.95))
    total = args.epochs * len(tr)
    warm = max(1, int(args.warmup * total))
    base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    cfg = vars(args) | {"encoder": enc_name, "lm_params": n_lm, "projector_params": n_proj, "vocab": len(tok)}
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    log = open(run / "log.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["epoch", "train_loss", "val_loss", "seconds"])

    best, bad, step = float("inf"), 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in tr:
            frac = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            frozen_lm = ep <= args.stage1_epochs
            for g, lr in zip(opt.param_groups, base):
                g["lr"] = 0.0 if (frozen_lm and not g.get("is_proj")) else lr * frac
            f = b["feats"].to(device, non_blocking=True) if "feats" in b else None
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model(f, b["ids"].to(device), b["attn"].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            n += 1
            step += 1
        vl = val_loss(model, va, device)
        w.writerow([ep, round(tot / n, 4), round(vl, 4), round(time.time() - t0, 1)])
        log.flush()
        print(f"epoch {ep:3d}  train {tot / n:.4f}  val {vl:.4f}")
        if ep <= args.stage1_epochs:          # stage 1: keep the best checkpoint but do not stop early
            if vl < best - 1e-4:
                best = vl
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                           run / "best.pt")
            continue
        if ep == args.stage1_epochs + 1 and args.stage1_epochs:
            best = float("inf")                # stage 2 starts its own early-stopping record
        if vl < best - 1e-4:
            best, bad = vl, 0
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                       run / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {ep}")
                break
    log.close()

    state = torch.load(run / "best.pt", map_location=device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    modes = ("real",) if args.variant == "text_only" else ("real", "shuffled", "zero")
    results = evaluate(model, split["test"], tok, feats, run, modes=modes, device=device,
                       max_new_tokens=args.max_new_tokens, no_repeat_ngram=args.no_repeat_ngram)
    out = {"run": run.name, "variant": args.variant, "encoder": enc_name, "seed": args.seed,
           "best_val_loss": best, "lm_params": n_lm, "modes": results}
    (run / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"saved {run / 'metrics.json'}")


if __name__ == "__main__":
    main()
