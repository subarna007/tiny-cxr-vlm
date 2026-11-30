"""PyTorch dataset over cached image tokens and tokenised reports."""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from .text import clean_report


class HFTokenizer:
    """Gives a Hugging Face tokenizer the same small interface as BPETokenizer."""

    def __init__(self, name: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.eos_id = self.tok.eos_token_id
        self.bos_id = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.eos_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos_id

    def __len__(self):
        return len(self.tok)

    def encode(self, text, add_special=True):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return [self.bos_id] + ids + [self.eos_id] if add_special else ids

    def decode(self, ids):
        ids = list(ids)
        if self.eos_id in ids:
            ids = ids[: ids.index(self.eos_id)]
        # pretrained tokenizers re-attach punctuation; normalise back to our text format
        return clean_report(self.tok.decode(ids, skip_special_tokens=True))


class ReportDataset(Dataset):
    """image_mode: 'real' | 'shuffled' (another study's images) | 'zero' (blank features)."""

    def __init__(self, studies, tokenizer, features: dict | None, max_text_len: int = 160,
                 image_mode: str = "real", shuffle_seed: int = 0):
        self.studies, self.tok, self.feats = studies, tokenizer, features
        self.max_text_len, self.image_mode = max_text_len, image_mode
        self.img_index = list(range(len(studies)))
        if image_mode == "shuffled":
            g = torch.Generator().manual_seed(shuffle_seed)
            order = torch.randperm(len(studies), generator=g).tolist()
            # each study takes the images of the next study in a random cycle,
            # so no study ever keeps its own images
            self.img_index = [0] * len(order)
            for k, i in enumerate(order):
                self.img_index[i] = order[(k + 1) % len(order)]

    def __len__(self):
        return len(self.studies)

    def _image(self, i):
        s = self.studies[self.img_index[i]]
        fr = self.feats[s.frontal]
        la = self.feats[s.lateral] if s.lateral and s.lateral in self.feats else fr
        x = torch.stack([fr, la])  # [2 views, T, D]
        return torch.zeros_like(x) if self.image_mode == "zero" else x

    def __getitem__(self, i):
        ids = self.tok.encode(self.studies[i].report)
        if len(ids) > self.max_text_len:
            ids = ids[: self.max_text_len - 1] + [self.tok.eos_id]
        item = {"ids": torch.tensor(ids, dtype=torch.long), "idx": i}
        if self.feats is not None:
            item["feats"] = self._image(i)
        return item


def make_collate(pad_id: int):
    def collate(batch):
        L = max(len(b["ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for r, b in enumerate(batch):
            ids[r, : len(b["ids"])] = b["ids"]
            attn[r, : len(b["ids"])] = 1
        out = {"ids": ids, "attn": attn, "idx": torch.tensor([b["idx"] for b in batch])}
        if "feats" in batch[0]:
            out["feats"] = torch.stack([b["feats"] for b in batch])
        return out

    return collate
