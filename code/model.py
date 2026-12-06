"""Weight-tied looped transformer (prelude -> shared block x T -> coda).

Mirrors the depth-recurrent recipe space we need for KG1:
  - input injection on/off (re-add embedded input every loop)
  - positional encoding: NoPE vs learned absolute
  - loop schedule handled by caller (fixed T vs length-proportional)

The forward optionally returns per-step hidden states and attention
patterns for the KG2 analysis.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, mask, need_weights=False):
        x = self.ln1(h)
        a, w = self.attn(x, x, x, attn_mask=mask, need_weights=need_weights,
                         average_attn_weights=False)
        h = h + a
        h = h + self.mlp(self.ln2(h))
        return h, w


class LoopedTransformer(nn.Module):
    def __init__(self, vocab, d=128, heads=4, layers=2, max_len=512,
                 pos="learned", inject=True):
        super().__init__()
        self.d = d
        self.inject = inject
        self.pos = pos
        self.emb = nn.Embedding(vocab, d)
        if pos == "learned":
            self.pemb = nn.Embedding(max_len, d)
        self.adapter = nn.Linear(2 * d, d) if inject else None
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.h0_scale = nn.Parameter(torch.tensor(1.0))

    def embed(self, idx):
        e = self.emb(idx)
        if self.pos == "learned":
            p = self.pemb(torch.arange(idx.shape[1], device=idx.device))
            e = e + p
        return e

    def forward(self, idx, T, collect=False, stream=False):
        """stream=True: token i is revealed only from loop i-1 onward
        (BOS always visible). Unrevealed positions contribute no embedding
        and cannot be attended to. Requires inject=True and T >= N-1."""
        B, N = idx.shape
        e = self.embed(idx)
        causal = torch.triu(torch.ones(N, N, device=idx.device, dtype=torch.bool), 1)
        h = e * self.h0_scale if not stream else torch.zeros_like(e)
        states, attns = [], []
        if collect:
            states.append(h.detach())
        for k in range(T):
            if stream:
                nrev = min(k + 2, N)  # BOS + tokens 1..k+1
                rev = torch.zeros(N, device=idx.device, dtype=torch.bool)
                rev[:nrev] = True
                mask = causal | ~rev.unsqueeze(0)   # block unrevealed keys
                h = self.adapter(torch.cat([h, e * rev.view(1, N, 1)], dim=-1))
            else:
                mask = causal
                if self.inject:
                    h = self.adapter(torch.cat([h, e], dim=-1))
            step_attn = []
            for blk in self.blocks:
                h, w = blk(h, mask, need_weights=collect)
                if collect:
                    step_attn.append(w.detach())
            if collect:
                states.append(h.detach())
                attns.append(step_attn)
        logits = self.head(self.ln_f(h))
        if collect:
            return logits, states, attns
        return logits
