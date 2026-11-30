"""Report generators: frozen image tokens -> projector -> decoder-only LM.

Three language-model settings share the same projector and training objective:

* ``scratch``   TinyGPT, a GPT-style decoder written and trained from scratch here
* ``pretrained`` a small pretrained causal LM (default SmolLM2-135M), fine-tuned
* ``text_only`` TinyGPT with no image prefix: it can only learn the report prior

Image tokens form a prefix. In TinyGPT the prefix is attended bidirectionally
(prefix-LM mask) and report tokens are causal.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------- projector
class Projector(nn.Module):
    """Maps cached encoder tokens [B, V, T, D] to LM-width prefix tokens [B, V*T, d]."""

    def __init__(self, in_dim: int, out_dim: int, tokens_per_view: int, n_views: int = 2, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(out_dim, out_dim)
        )
        self.view = nn.Parameter(torch.randn(n_views, 1, out_dim) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, tokens_per_view, out_dim) * 0.02)

    def forward(self, feats):
        b, v, t, _ = feats.shape
        x = self.net(feats.float()) + self.view[:v] + self.pos[:, :t]
        return x.reshape(b, v * t, -1)


# ----------------------------------------------------------------------- TinyGPT
class Block(nn.Module):
    def __init__(self, d: int, n_head: int, dropout: float):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))
        self.drop = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        b, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q, k, v = (z.view(b, L, self.n_head, d // self.n_head).transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        x = x + self.resid_drop(self.proj(a.transpose(1, 2).reshape(b, L, d)))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """Pre-LayerNorm GPT decoder with learned positions and tied input/output embeddings."""

    def __init__(self, vocab_size: int, d_model=384, n_layer=6, n_head=6, max_len=384, dropout=0.1):
        super().__init__()
        self.d_model, self.max_len = d_model, max_len
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        for n, p in self.named_parameters():  # GPT-2 style scaled init of residual projections
            if n.endswith("proj.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def embed(self, ids):
        return self.tok(ids)

    def forward(self, x, prefix_len: int = 0):
        L = x.shape[1]
        assert L <= self.max_len, f"sequence {L} longer than max_len {self.max_len}"
        i = torch.arange(L, device=x.device)
        mask = (i[None, :] <= i[:, None]) | (i[None, :] < prefix_len)  # causal + bidirectional prefix
        x = self.drop(x + self.pos(i)[None])
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln_f(x))


# ------------------------------------------------------------------ the full model
class ReportGenerator(nn.Module):
    def __init__(self, variant: str, vocab_size: int | None = None, feat_dim: int | None = None,
                 tokens_per_view: int = 50, n_views: int = 2, lm_name: str = "HuggingFaceTB/SmolLM2-135M",
                 d_model=384, n_layer=6, n_head=6, max_len=384, dropout=0.1):
        super().__init__()
        assert variant in ("scratch", "pretrained", "text_only")
        self.variant = variant
        self.use_image = variant != "text_only"
        if variant == "pretrained":
            from transformers import AutoModelForCausalLM

            self.lm = AutoModelForCausalLM.from_pretrained(lm_name, torch_dtype=torch.float32)  # fp32 master weights for AMP
            width = self.lm.get_input_embeddings().embedding_dim
        else:
            self.lm = TinyGPT(vocab_size, d_model, n_layer, n_head, max_len, dropout)
            width = d_model
        self.projector = Projector(feat_dim, width, tokens_per_view, n_views, dropout) if self.use_image else None

    # helpers -------------------------------------------------------------
    def _embed(self, ids):
        if self.variant == "pretrained":
            return self.lm.get_input_embeddings()(ids)
        return self.lm.embed(ids)

    def _prefix(self, feats):
        return self.projector(feats) if self.use_image else None

    def _run(self, x, prefix_len, attn=None):
        if self.variant == "pretrained":
            return self.lm(inputs_embeds=x, attention_mask=attn).logits
        return self.lm(x, prefix_len)

    # training ------------------------------------------------------------
    def forward(self, feats, ids, attn):
        """ids: [B, L] = <bos> report <eos> <pad>...; attn: [B, L] 1 for real tokens."""
        tok = self._embed(ids)
        pre = self._prefix(feats)
        P = 0 if pre is None else pre.shape[1]
        x = tok if pre is None else torch.cat([pre.to(tok.dtype), tok], 1)
        full_attn = attn if pre is None else torch.cat([attn.new_ones(attn.shape[0], P), attn], 1)
        logits = self._run(x, P, full_attn)[:, P:-1]
        target = ids[:, 1:].masked_fill(attn[:, 1:] == 0, -100)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)

    # generation ----------------------------------------------------------
    @torch.no_grad()
    def generate(self, feats, bos_id: int, eos_id: int, max_new_tokens=120, no_repeat_ngram=3, pad_id: int = 0,
                 batch_size: int | None = None):
        b = feats.shape[0] if feats is not None else batch_size
        device = next(self.parameters()).device
        start = torch.full((b, 1), bos_id, dtype=torch.long, device=device)
        pre = self._prefix(feats) if feats is not None else None
        if self.variant == "pretrained":
            x = self._embed(start)
            x = torch.cat([pre.to(x.dtype), x], 1)
            out = self.lm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=device),
                                   max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                   no_repeat_ngram_size=no_repeat_ngram, eos_token_id=eos_id, pad_token_id=pad_id)
            return out.tolist()
        return self._greedy_tiny(pre, start, eos_id, max_new_tokens, no_repeat_ngram)

    def _greedy_tiny(self, pre, start, eos_id, max_new_tokens, n):
        P = 0 if pre is None else pre.shape[1]
        max_new_tokens = min(max_new_tokens, self.lm.max_len - P - 1)
        ids = start
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        for _ in range(max_new_tokens):
            tok = self._embed(ids)
            x = tok if pre is None else torch.cat([pre.to(tok.dtype), tok], 1)
            logits = self.lm(x, P)[:, -1].float()
            if n and ids.shape[1] >= n:
                seqs = ids.tolist()
                for r, s in enumerate(seqs):
                    prefix = tuple(s[-(n - 1):])
                    banned = {s[j + n - 1] for j in range(len(s) - n + 1) if tuple(s[j:j + n - 1]) == prefix}
                    if banned:
                        logits[r, list(banned)] = -float("inf")
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            done |= nxt == eos_id
            if done.all():
                break
        return ids[:, 1:].tolist()


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())
