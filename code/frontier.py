"""E1: computation-frontier heatmaps + frontier speed.

For each checkpoint and each length n: decode labels after every loop with
extra loop budget (T_max = 2.5x the schedule), score per (loop, position)
accuracy against ground truth, and extract:

  front(t) = max position p such that positions 1..p all have acc >= 0.9
             at loop t  (contiguous solved prefix)
  v        = OLS slope of front(t) over the loops where front is growing
             (positions per loop = frontier speed)

Writes frontier.json per run: heatmaps (loops x positions, coarse), front
curves, v per n, and v vs model scale for the capacity-exchange-rate plot.
"""

import argparse, json, os
import torch

from model import LoopedTransformer
from train2 import SCALES, make_gen, loops_for
from tau import per_loop_labels


@torch.no_grad()
def frontier_for(model, gen, n, T, device, stream, batch=256, acc_thr=0.9):
    inp, tgt = gen(batch, n, device, None)
    m = (tgt != -100)
    labels = per_loop_labels(model, inp, T, stream)         # (T,B,N)
    acc = ((labels == tgt.unsqueeze(0)) & m.unsqueeze(0)).float().sum(1) \
        / m.float().sum(0).clamp(min=1)                     # (T,N)
    acc = acc[:, 1:]                                        # drop BOS col
    front = []
    for t in range(acc.shape[0]):
        row = acc[t]
        solved = (row >= acc_thr).tolist()
        p = 0
        while p < n and solved[p]:
            p += 1
        front.append(p)
    # frontier speed: slope over strictly-growing segment
    ts = [t for t in range(1, len(front)) if front[t] > front[t - 1]]
    v = None
    if len(ts) >= 2:
        t0, t1 = ts[0] - 1, ts[-1]
        v = (front[t1] - front[t0]) / max(t1 - t0, 1)
    return {"n": n, "T": T, "front": front, "v": v,
            "final_acc_tail": round(acc[-1, -4:].mean().item(), 3),
            "heatmap": [[round(x, 2) for x in acc[t].tolist()]
                        for t in range(acc.shape[0])]}


def analyze(rundir, device="cuda"):
    res = json.load(open(os.path.join(rundir, "result.json")))
    a = res["args"]
    if "scale" in a:
        sc = SCALES[a["scale"]]
        heads = sc["heads"]
    else:
        sc = dict(d=a["d"], layers=a["layers"]); heads = 4
    task = a["task"]
    stream = bool(a.get("stream", 0))
    gen, vocab = make_gen(task)
    model = LoopedTransformer(vocab, d=sc["d"], heads=heads,
                              layers=sc["layers"], pos=a.get("pos", "nope"),
                              inject=bool(a.get("inject", 1)) or stream).to(device)
    model.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                     map_location=device, weights_only=True))
    model.eval()
    out = {"args": {k: a[k] for k in ("task",) },
           "scale": a.get("scale", f"d{sc['d']}L{sc['layers']}"), "cells": []}
    for n in (16, 32, 64):
        if stream:
            T = n + 2
        elif a.get("tsched") in ("log", "fixed", "prop"):
            T = max(int(loops_for(a["tsched"], n) * 2.5), 16)
        else:  # pilot models
            T = int(n * 1.5) if a.get("tsched") == "prop" else 24
        out["cells"].append(frontier_for(model, gen, n, min(T, 64),
                                         device, stream))
    with open(os.path.join(rundir, "frontier.json"), "w") as f:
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
        if os.path.exists(os.path.join(rd, "frontier.json")):
            continue
        try:
            o = analyze(rd)
            for c in o["cells"]:
                if c["v"] is not None:
                    print(f"{name} n={c['n']} v={c['v']:.2f} "
                          f"front_final={c['front'][-1]}/{c['n']}", flush=True)
        except Exception as ex:
            print(name, "FAILED", repr(ex), flush=True)


if __name__ == "__main__":
    main()
