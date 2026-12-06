"""Halting rule from the budget law: T* = ceil(n / v_hat) + slack.

For each model: estimate v_hat from ID lengths (n<=32) only; then for
each OOD n, compare accuracy and compute cost of:
  fixed-T      : the schedule's own T(n)
  oracle-sweep : best accuracy over T grid (upper bound, expensive)
  halting rule : T* = ceil(n / v_hat) + s for s in {0, 2, 4}
Emits accuracy-vs-compute points -> halting.json.
"""

import argparse, json, os, math
import torch

from race2 import id_head_metrics
from train2 import SCALES, make_gen, loops_for, evaluate
from model import LoopedTransformer


@torch.no_grad()
def run(rundir, device="cuda"):
    res = json.load(open(os.path.join(rundir, "result.json")))
    a = res["args"]
    sc = SCALES[a["scale"]]
    gen, vocab = make_gen(a["task"])
    m = LoopedTransformer(vocab, d=sc["d"], heads=sc["heads"],
                          layers=sc["layers"], pos=a.get("pos", "nope"),
                          inject=True).to(device)
    m.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                 map_location=device, weights_only=True))
    m.eval()
    idm = id_head_metrics(rundir, device)
    v_hat = idm.get("v32") or idm.get("v16")
    if not v_hat or v_hat <= 0:
        return {"error": "no v_hat"}
    out = {"v_hat": round(v_hat, 3), "cells": {}}
    for n in (48, 64, 96):
        row = {}
        Tsched = n if a["tsched"] == "prop" else loops_for(a["tsched"], n)
        acc, ptok = evaluate(m, gen, n, Tsched, device, False, iters=2)
        row["fixed"] = {"T": Tsched, "ptok": round(ptok, 3)}
        best = (0, 0)
        for T in range(4, min(int(n * 1.6) + 8, 160), 4):
            acc, ptok = evaluate(m, gen, n, T, device, False,
                                 batch=128, iters=1)
            if ptok > best[1]:
                best = (T, ptok)
        row["oracle"] = {"T": best[0], "ptok": round(best[1], 3)}
        for slack in (0, 2, 4):
            Tstar = math.ceil(n / v_hat) + slack
            acc, ptok = evaluate(m, gen, n, Tstar, device, False, iters=2)
            row[f"rule_s{slack}"] = {"T": Tstar, "ptok": round(ptok, 3)}
        out["cells"][n] = row
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rundirs", nargs="+")
    args = p.parse_args()
    allout = {}
    for rd in args.rundirs:
        allout[os.path.basename(rd)] = run(rd)
        print(os.path.basename(rd), json.dumps(allout[os.path.basename(rd)])[:200], flush=True)
    with open("halting.json", "w") as f:
        json.dump(allout, f, indent=1)
