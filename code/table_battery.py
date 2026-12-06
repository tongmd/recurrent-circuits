"""Table battery: inference-only sweeps over all checkpoints to fill paper
tables. Emits tables.json.

T1 rescue surface : ptok at n in {16,32,64} x T in {4,8,12,16,24,32,48}
                    for representative task x schedule groups
T2 frontier speeds: v per run (from frontier.json), grouped
T3 repair index   : cone self-damage behind frontier for representative runs
T4 overthinking   : ptok at T = 1x/2x/4x schedule budget
"""

import json, os, math
import torch

from model import LoopedTransformer
from train2 import SCALES, make_gen, loops_for, evaluate
from e2_cone import run_cone

DEVICE = "cuda"

GROUPS = {  # label -> (glob prefix, task)
    "s4-log-s": "s4_s_log_inj1_s",
    "s4-log-m": "s4_m_log_inj1_s",
    "s4-log-l": "s4_l_log_inj1_s",
    "a5-prop-s": "a5v2_s_prop_hz_s",
    "s4-prop": "s4v2_s_prop_s",
    "s4-t0.25": "s4v4_s_tmul0.25_s",
    "s4-t0.5": "s4v4_s_tmul0.5_s",
    "s4-t2": "s4v4_s_tmul2.0_s",
    "z60-log-s": "z60_s_log_inj1_s",
    "s5-opfirst": "s5of_m_prop_hz_s",
    "ann-a5-p2l": "a5ann_prop2log_s",
    "ann-s4-p2l": "s4ann_prop2log_s",
    "ann-s4-l2p": "s4ann_log2prop_s",
    "eth-prop": "eth_prop_s",
}


def load_model(rd):
    res = json.load(open(os.path.join(rd, "result.json")))
    a = res["args"]
    if "scale" in a:
        sc = SCALES[a["scale"]]; heads = sc["heads"]
    else:
        sc = dict(d=128, layers=2); heads = 4
    task = a.get("task", "parity")
    gen, vocab = make_gen(task)
    m = LoopedTransformer(vocab, d=sc["d"], heads=heads, layers=sc["layers"],
                          pos=a.get("pos", "nope"), inject=True).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(rd, "model.pt"),
                                 map_location=DEVICE, weights_only=True))
    m.eval()
    return m, gen, a


def main():
    out = {"rescue": {}, "speeds": {}, "repair": {}, "overthink": {}}
    for label, prefix in GROUPS.items():
        runs = sorted(d for d in os.listdir("runs2") if d.startswith(prefix)
                      and os.path.exists(f"runs2/{d}/result.json"))
        if not runs:
            continue
        # T2: speeds
        vs, unis = [], []
        for r in runs:
            fj = f"runs2/{r}/frontier.json"
            if os.path.exists(fj):
                fr = json.load(open(fj))
                rv = [c["v"] for c in fr["cells"] if c.get("v")]
                if rv:
                    vs.append(sorted(rv)[len(rv) // 2])
                for c in fr["cells"]:
                    if c["n"] == 64:
                        unis.append(c["front"][-1] / 64)
        out["speeds"][label] = {"n_runs": len(runs), "v": vs, "uni64": unis}
        # T1/T4: rescue + overthink on up to 3 best runs
        grid = {}
        for r in runs[:3]:
            try:
                m, gen, a = load_model(f"runs2/{r}")
            except Exception:
                continue
            for n in (16, 32, 64):
                for T in (4, 8, 12, 16, 24, 32, 48):
                    if T > 72: continue
                    _, ptok = evaluate(m, gen, n, T, DEVICE, False,
                                       batch=128, iters=1)
                    grid.setdefault(f"n{n}_T{T}", []).append(round(ptok, 3))
            del m
            torch.cuda.empty_cache()
        out["rescue"][label] = {k: round(sum(v) / len(v), 3)
                                for k, v in grid.items() if v}
    # T3: repair index on representative single checkpoints
    for label, run, n in [("a5-prop", "a5v2_s_prop_hz_s0", 32),
                          ("s4-log", "s4_s_log_inj1_s1", 32),
                          ("s4-t0.5", "s4v4_s_tmul0.5_s1", 32),
                          ("s5-opfirst", "s5of_m_prop_hz_s0", 32),
                          ("ann-a5", "a5ann_prop2log_s0", 32),
                          ("eth-prop", "eth_prop_s2", 32)]:
        cj = f"runs2/{run}/cone.json"
        if not os.path.exists(cj):
            try:
                run_cone(f"runs2/{run}", n=n,
                         T_override=(18 if "log" in label else 0))
            except Exception as ex:
                out["repair"][label] = {"err": repr(ex)[:60]}
                continue
        if os.path.exists(cj):
            o = json.load(open(cj))
            selfd, cnt = [], 0
            T = o["T"]
            for t in o["t_grid"]:
                for i in o["i_grid"]:
                    d = o["damage"].get(f"t{t}_i{i}_resample")
                    if d and t > i:  # behind a v>=1 frontier
                        selfd.append(d[i - 1]); cnt += 1
            if selfd:
                out["repair"][label] = {
                    "mean_self_damage_behind": round(sum(selfd) / len(selfd), 3),
                    "cells": cnt}
    with open("tables.json", "w") as f:
        json.dump(out, f, indent=1)
    print("tables.json written")


if __name__ == "__main__":
    main()
