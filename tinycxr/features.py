"""Encode every image once with a frozen vision encoder and cache the tokens.

The encoder is never fine-tuned, so caching makes every later experiment
(several LMs x several seeds x image ablations) cheap on a single 16 GB GPU.

Each image becomes 1 + pool*pool tokens: the CLS token plus the patch grid
average-pooled to pool x pool (default 7x7 -> 50 tokens of width D).

    python -m tinycxr.features --data-root DATA --encoder microsoft/rad-dino --out features/rad-dino.pt
"""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from .data import find_image_dir, load_studies


class _Images(torch.utils.data.Dataset):
    """Decodes and downsizes images in worker processes; the source PNGs are ~2048 px."""

    def __init__(self, paths, short_side):
        self.paths, self.short = paths, short_side

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i])
        img.draft("L", (self.short, self.short))
        img = img.convert("L")
        w, h = img.size
        s = self.short / min(w, h)
        if s < 1:
            img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        return img.convert("RGB")


@torch.no_grad()
def encode(images, model, processor, pool: int, device):
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        h = model(pixel_values=inputs["pixel_values"]).last_hidden_state  # [B, 1 + R + N, D]
    h = h.float()
    cls = h[:, :1]
    n = h.shape[1] - 1
    g = int(math.isqrt(n))
    patches = h[:, -g * g:]  # drop any register tokens that sit between CLS and patches
    b, _, d = patches.shape
    grid = patches.reshape(b, g, g, d).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(grid, pool).flatten(2).transpose(1, 2)  # [B, pool*pool, D]
    return torch.cat([cls, pooled], 1).half().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--encoder", default="microsoft/rad-dino")
    ap.add_argument("--pool", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from transformers import AutoImageProcessor, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder).to(device).eval()

    studies = load_studies(args.data_root)
    files = sorted({f for s in studies for f in (s.frontal, s.lateral) if f})
    img_dir = find_image_dir(Path(args.data_root), files[0])

    short = 518
    size = getattr(processor, "size", None) or {}
    if isinstance(size, dict):
        short = size.get("shortest_edge") or size.get("height") or short
    loader = torch.utils.data.DataLoader(_Images([img_dir / n for n in files], short), batch_size=args.batch_size,
                                         num_workers=args.workers, collate_fn=list)
    feats, k = {}, 0
    for imgs in tqdm(loader, desc=f"encoding with {args.encoder}"):
        out = encode(imgs, model, processor, args.pool, device)
        feats.update(zip(files[k:k + len(imgs)], out))
        k += len(imgs)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    dim = next(iter(feats.values())).shape[-1]
    torch.save({"encoder": args.encoder, "pool": args.pool, "dim": dim, "features": feats}, args.out)
    print(f"saved {len(feats)} images x {1 + args.pool ** 2} tokens x {dim} to {args.out}")


if __name__ == "__main__":
    main()
