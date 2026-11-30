"""A small byte-pair-encoding tokenizer written from scratch.

Trained only on the training-split reports, so the from-scratch LM sees no text
from outside IU X-Ray. Words are split on whitespace (reports are already
normalised by `text.clean_report`) and a "</w>" end-of-word marker keeps
decoding lossless.
"""
from __future__ import annotations

import json
from collections import Counter

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
EOW = "</w>"


def _pairs(word):
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class BPETokenizer:
    def __init__(self, vocab: dict[str, int], merges: list[tuple[str, str]]):
        self.vocab = vocab
        self.inv = {i: t for t, i in vocab.items()}
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (vocab[t] for t in (PAD, BOS, EOS, UNK))
        self._cache: dict[str, list[str]] = {}

    def __len__(self):
        return len(self.vocab)

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, texts, vocab_size: int = 1024, min_freq: int = 2) -> "BPETokenizer":
        word_freq = Counter(w for t in texts for w in t.split())
        words = {w: tuple(w) + (EOW,) for w in word_freq}
        symbols = sorted({c for w in words.values() for c in w})
        vocab = {t: i for i, t in enumerate([PAD, BOS, EOS, UNK] + symbols)}
        merges = []
        while len(vocab) < vocab_size:
            stats = Counter()
            for w, seq in words.items():
                f = word_freq[w]
                for i in range(len(seq) - 1):
                    stats[seq[i], seq[i + 1]] += f
            if not stats:
                break
            best, freq = max(stats.items(), key=lambda kv: (kv[1], kv[0]))
            if freq < min_freq:
                break
            merges.append(best)
            new = best[0] + best[1]
            vocab[new] = len(vocab)
            for w, seq in words.items():
                if len(seq) < 2:
                    continue
                out, i = [], 0
                while i < len(seq):
                    if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best:
                        out.append(new)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                words[w] = tuple(out)
        return cls(vocab, merges)

    # --------------------------------------------------------------- encoding
    def _bpe(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        seq = list(word) + [EOW]
        while len(seq) > 1:
            cand = [(self.ranks.get(p, 1 << 30), p) for p in _pairs(seq)]
            rank, pair = min(cand)
            if rank == 1 << 30:
                break
            out, i = [], 0
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
                    out.append(seq[i] + seq[i + 1])
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        self._cache[word] = seq
        return seq

    def encode(self, text: str, add_special: bool = True) -> list[int]:
        ids = [self.vocab.get(t, self.unk_id) for w in text.split() for t in self._bpe(w)]
        return [self.bos_id] + ids + [self.eos_id] if add_special else ids

    def decode(self, ids) -> str:
        toks = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            toks.append(self.inv.get(i, ""))
        return "".join(toks).replace(EOW, " ").strip()

    # ------------------------------------------------------------ persistence
    def save(self, path):
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f)

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        with open(path) as f:
            d = json.load(f)
        return cls(d["vocab"], d["merges"])
