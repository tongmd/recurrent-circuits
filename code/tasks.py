"""Task generators for looped-transformer pilot.

Two n-RASP-L-style tasks with known per-step iterative algorithms:

1. parity: input = bit string b_1..b_n, target = prefix parity at every
   position (sequence-to-sequence so the model must maintain running state;
   final answer = parity of the whole string). The canonical iterative
   algorithm processes one "propagation step" per loop.

2. carry: increment-with-carry. Input = digit string (base 10) plus an
   "add 1" instruction; target = the incremented digit string. Carry
   propagation length is controlled so that loop t must resolve carry at
   depth t. We generate strings with a controlled carry-chain length k
   (number of trailing 9s), so the required number of sequential steps is
   exactly k+1.

Both tasks emit (input_ids, target_ids, loss_mask). Vocab is shared.
Lengths are parameterized so train/test length splits are easy.
"""

import torch

# ---------------------------------------------------------------------------
# shared vocab
# PAD=0, BOS=1, SEP=2, bits/digits start at 3
PAD, BOS, SEP = 0, 1, 2
BIT0, BIT1 = 3, 4            # parity task tokens
DIG0 = 5                     # carry task digits: 5..14 == digits 0..9
VOCAB_SIZE = 15


def gen_parity(batch, n, device="cpu", generator=None):
    """Prefix-parity task.

    input:  BOS b_1 .. b_n
    target: at position of b_i, predict prefix parity of b_1..b_i (BIT0/BIT1).
    """
    bits = torch.randint(0, 2, (batch, n), device=device, generator=generator)
    prefix = torch.cumsum(bits, dim=1) % 2
    inp = torch.full((batch, n + 1), PAD, dtype=torch.long, device=device)
    inp[:, 0] = BOS
    inp[:, 1:] = bits + BIT0
    tgt = torch.full_like(inp, -100)
    tgt[:, 1:] = prefix + BIT0
    return inp, tgt


def gen_carry(batch, n, device="cpu", generator=None, max_chain=None):
    """Increment with controlled carry chains, LSB-first ordering.

    Digits are emitted least-significant first so the carry propagates
    left-to-right and is computable under causal attention.

    input:  BOS d_1 .. d_n  (d_1 LEAST significant)
    target: at position of d_i, predict digit i of (number + 1), LSB-first.
    Leading-9 chain (in LSB order) length sampled uniformly in [0, max_chain].
    """
    if max_chain is None:
        max_chain = n - 1
    digits = torch.randint(0, 9, (batch, n), device=device, generator=generator)  # 0..8, avoid accidental 9s
    k = torch.randint(0, max_chain + 1, (batch,), device=device, generator=generator)
    # set first k positions (least significant digits) to 9
    ar = torch.arange(n, device=device).unsqueeze(0)
    chain = ar < k.unsqueeze(1)
    digits = torch.where(chain, torch.full_like(digits, 9), digits)
    # compute digits of number+1
    out = digits.clone()
    out[chain] = 0
    rows = torch.arange(batch, device=device)
    has_head = k < n
    out[rows[has_head], k[has_head]] = digits[rows[has_head], k[has_head]] + 1

    inp = torch.full((batch, n + 1), PAD, dtype=torch.long, device=device)
    inp[:, 0] = BOS
    inp[:, 1:] = digits + DIG0
    tgt = torch.full_like(inp, -100)
    tgt[:, 1:] = out + DIG0
    return inp, tgt


TASKS = {"parity": gen_parity, "carry": gen_carry}
