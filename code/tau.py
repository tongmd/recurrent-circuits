"""tau(n, i) convergence-time instrument + frontier-resolved skip (Stage 2).

tau_pred(n, i): first loop k at which the decoded label at position i equals
the final-loop label and never changes afterwards. Measured on examples the
model solves. Reported per length n:
  tau_last(n)  = median tau at the last position
  tau_slope    = OLS slope of tau_last vs log2(n)  and vs n
Classes (pre-registered):
  shortcut/refiner : tau_last flat in n        (slope_log ~ 0)
  scan             : tau_last ~ log2 n         (slope_log ~ 1 per level-pack)
  serial           : tau_last ~ n              (slope_lin ~ 1)

Frontier skip: at the largest eval n with base acc >= 0.9, skip k consecutive
loops (identity substitution; streaming keeps the injection) at every start
offset; retention measured on solved examples, reported per (k, offset),
offsets binned relative to tau-hat (before/after convergence).
Calibration contract:
  pilot parity checkpoints -> flat tau, retention ~1 everywhere
  streaming positive control -> tau ~ n, retention collapses for offsets < n
"""

import argparse, json, math, os
import torch
import torch.nn.functional as F

from model import LoopedTransformer
from train2 import SCALES, make_gen, loops_for


@torch.no_grad()
def per_loop_labels(model, inp, T, stream):
    """Decode argmax labels after every loop. Returns (T, B, N) longs."""
    _, states, _ = model(inp, T, collect=True, stream=stream)
    outs = []
    for h in states[1:]:
        outs.append(model.head(model.ln_f(h)).argmax(-1))
    return torch.stack(outs)


def tau_from_labels(labels):
    """labels: (T,B,N). tau[b,i] = first k s.t. labels[k:,b,i] all equal final."""
    T = labels.shape[0]
    final = labels[-1]
    stable = (labels == final.unsqueeze(0))          # (T,B,N)
    suffix_ok = torch.flip(torch.cumprod(torch.flip(stable.int(), [0]), 0), [0]).bool()
    tau = torch.full(final.shape, T - 1, dtype=torch.long)
    for k in range(T - 1, -1, -1):
        tau[suffix_ok[k]] = k
    return tau


@torch.no_grad()
def loop_fn(model, inp, stream_k=None):
    e = model.embed(inp)
    N = inp.shape[1]
    causal = torch.triu(torch.ones(N, N, device=inp.device, dtype=torch.bool), 1)

    def f(h, k):
        if stream_k is not None:
            nrev = min(k + 2, N)
            rev = torch.zeros(N, device=inp.device, dtype=torch.bool)
            rev[:nrev] = True
            mask = causal | ~rev.unsqueeze(0)
            h = model.adapter(torch.cat([h, e * rev.view(1, N, 1)], dim=-1))
        else:
            mask = causal
            if model.inject:
                h = model.adapter(torch.cat([h, e], dim=-1))
        for blk in model.blocks:
            h, _ = blk(h, mask)
        return h
    return f


@torch.no_grad()
def skip_curve(model, gen, n, T, device, stream, batch=256, ks=(1, 2, 4)):
    inp, tgt = gen(batch, n, device, None)
    m = tgt != -100
    logits, states, _ = model(inp, T, collect=True, stream=stream)
    correct = ((logits.argmax(-1) == tgt) | ~m).all(1)
    nc = int(correct.sum())
    if nc < 16:
        return None
    f = loop_fn(model, inp, stream_k=stream or None)
    out = {}
    for k in ks:
        for start in range(0, T - k):
            h = states[start].clone()
            # skip loops [start, start+k): identity on the block, but streaming
            # still reveals (handled by loop index in f when we resume)
            for step in range(start + k, T):
                h = f(h, step)
            lg = model.head(model.ln_f(h))
            ok = ((lg.argmax(-1) == tgt) | ~m).all(1)
            out[f"k{k}_s{start}"] = round(((ok & correct).float().sum() / nc).item(), 4)
    return {"n": n, "T": T, "base_correct": nc, "retention": out}


def analyze(rundir, device="cuda"):
    res = json.load(open(os.path.join(rundir, "result.json")))
    a = res["args"]
    # pilot checkpoints have no "scale"; reconstruct
    if "scale" in a:
        sc = SCALES[a["scale"]]
        task, stream, tsched = a["task"], bool(a.get("stream", 0)), a["tsched"]
    else:
        sc = dict(d=a["d"], heads=4, layers=a["layers"])
        task, stream, tsched = a["task"], False, None
    gen, vocab = make_gen(task)
    model = LoopedTransformer(vocab, d=sc["d"], heads=sc["heads"],
                              layers=sc["layers"], pos=a.get("pos", "nope"),
                              inject=bool(a.get("inject", 1)) or stream).to(device)
    model.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                     map_location=device))
    model.eval()

    def T_for(n):
        if tsched:
            return loops_for(tsched, n)
        return n if a.get("tsched") == "prop" else a["train_max_n"]

    taus, frontier = {}, None
    for n in (8, 16, 32, 64, 128):
        T = T_for(n)
        inp, tgt = gen(256, n, device, None)
        m = tgt != -100
        labels = per_loop_labels(model, inp, T, stream)
        correct = ((labels[-1] == tgt) | ~m).all(1)
        acc = correct.float().mean().item()
        if int(correct.sum()) >= 16:
            tau = tau_from_labels(labels.cpu())[correct.cpu()]
            tau_last = tau[:, -1].float().median().item()
            tau_max = tau.max(dim=1).values.float().median().item()
            taus[n] = {"acc": round(acc, 3), "T": T,
                       "tau_last": tau_last, "tau_max": tau_max}
            if acc >= 0.9:
                frontier = n
        else:
            taus[n] = {"acc": round(acc, 3), "T": T}
    # slopes over lengths with tau defined
    xs = [n for n in taus if "tau_max" in taus[n]]
    slope_log = slope_lin = None
    if len(xs) >= 3:
        ys = [taus[n]["tau_max"] for n in xs]
        lx = [math.log2(n) for n in xs]
        def ols(x, y):
            mx, my = sum(x) / len(x), sum(y) / len(y)
            den = sum((a - mx) ** 2 for a in x)
            return sum((a - mx) * (b - my) for a, b in zip(x, y)) / den if den else None
        slope_log, slope_lin = ols(lx, ys), ols(list(map(float, xs)), ys)
    skip = skip_curve(model, gen, frontier, T_for(frontier), device, stream) if frontier else None
    out = {"taus": taus, "tau_slope_log2": slope_log, "tau_slope_n": slope_lin,
           "frontier_n": frontier, "skip": skip}
    with open(os.path.join(rundir, "tau.json"), "w") as f:
        json.dump(out, f)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs2")
    p.add_argument("--only", default=None)
    args = p.parse_args()
    for name in sorted(os.listdir(args.runs)):
        rd = os.path.join(args.runs, name)
        if not os.path.exists(os.path.join(rd, "model.pt")):
            continue
        if args.only and args.only not in name:
            continue
        if os.path.exists(os.path.join(rd, "tau.json")):
            continue
        try:
            o = analyze(rd)
            sl = o["tau_slope_log2"]
            print("%s frontier=%s slope_log2=%s slope_n=%s" % (
                name, o["frontier_n"],
                None if sl is None else round(sl, 3),
                None if o["tau_slope_n"] is None else round(o["tau_slope_n"], 4)),
                flush=True)
        except Exception as ex:
            print(name, "FAILED", repr(ex), flush=True)


if __name__ == "__main__":
    main()
