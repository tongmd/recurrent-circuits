"""Group word-problem task generators (Stage 2).

Prefix-product (cumulative composition) over a finite group:
  input:  BOS g_1 .. g_n     (group-element tokens)
  target: at position i, the index of g_1 * g_2 * ... * g_i

Groups:
  s5  : symmetric group S5, 120 elements — NC1-complete word problem
  s4  : symmetric group S4, 24 elements  — solvable control
  z60 : cyclic group Z60, 60 elements    — abelian control

Token layout: PAD=0, BOS=1, group elements start at 2.
Convention: composition (a*b)(x) = a(b(x)); prefix p_i = p_{i-1} * g_i.
"""

import itertools
import torch

PAD, BOS = 0, 1
ELT0 = 2


def _perm_group(k):
    elems = sorted(itertools.permutations(range(k)))
    idx = {p: i for i, p in enumerate(elems)}
    V = len(elems)
    table = torch.zeros(V, V, dtype=torch.long)
    for i, a in enumerate(elems):
        for j, b in enumerate(elems):
            table[i, j] = idx[tuple(a[b[x]] for x in range(k))]
    return table


def _cyclic_group(m):
    r = torch.arange(m)
    return (r.unsqueeze(1) + r.unsqueeze(0)) % m


_TABLES = {}


def group_table(name):
    if name not in _TABLES:
        _TABLES[name] = {"s5": lambda: _perm_group(5),
                         "s4": lambda: _perm_group(4),
                         "z60": lambda: _cyclic_group(60)}[name]()
    return _TABLES[name]


def group_size(name):
    return {"s5": 120, "s4": 24, "z60": 60}[name]


def vocab_size(name):
    return ELT0 + group_size(name)


def gen_group(name, batch, n, device="cpu", generator=None):
    V = group_size(name)
    table = group_table(name).to(device)
    g = torch.randint(0, V, (batch, n), device=device, generator=generator)
    # iterative prefix product via flat table lookup
    flat = table.reshape(-1)
    p = g[:, 0].clone()
    prods = [p]
    for i in range(1, n):
        p = flat[p * V + g[:, i]]
        prods.append(p)
    prod = torch.stack(prods, dim=1)
    inp = torch.full((batch, n + 1), PAD, dtype=torch.long, device=device)
    inp[:, 0] = BOS
    inp[:, 1:] = g + ELT0
    tgt = torch.full_like(inp, -100)
    tgt[:, 1:] = prod + ELT0
    return inp, tgt


def selftest():
    import random
    for name, k in [("s5", 5), ("s4", 4)]:
        elems = sorted(itertools.permutations(range(k)))
        inp, tgt = gen_group(name, 32, 12)
        for b in range(32):
            toks = (inp[b, 1:] - ELT0).tolist()
            p = list(range(k))
            for i, t in enumerate(toks):
                gperm = elems[t]
                p = [p[gperm[x]] for x in range(k)]  # p = p ∘ g
                assert tuple(p) == elems[tgt[b, i + 1] - ELT0], (name, b, i)
    inp, tgt = gen_group("z60", 32, 20)
    s = torch.cumsum(inp[:, 1:] - ELT0, dim=1) % 60
    assert (s == tgt[:, 1:] - ELT0).all()
    # associativity spot-check on tables
    for name in ("s5", "s4", "z60"):
        T = group_table(name)
        V = T.shape[0]
        for _ in range(200):
            a, b, c = (random.randrange(V) for _ in range(3))
            assert T[T[a, b], c] == T[a, T[b, c]], name
    print("group selftest OK")


if __name__ == "__main__":
    selftest()
