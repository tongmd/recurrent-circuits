"""Final KG2 verdict with tie-aware Spearman (scipy) on pass-1 + pass-2 metrics."""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr


def partial_spearman(x, y, z):
    rxy = spearmanr(x, y).statistic
    rxz = spearmanr(x, z).statistic
    ryz = spearmanr(y, z).statistic
    den = np.sqrt((1 - rxz**2) * (1 - ryz**2))
    return (rxy - rxz * ryz) / den if den > 1e-9 else float("nan")


def load(runs="runs"):
    rows = []
    for name in sorted(os.listdir(runs)):
        p1, p2 = f"{runs}/{name}/analysis.json", f"{runs}/{name}/analysis2.json"
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue
        o, o2 = json.load(open(p1)), json.load(open(p2))
        a, ev = o["args"], o["evals"]
        tm = a["train_max_n"]
        t32 = 32 if a["tsched"] == "prop" else tm
        t48 = 48 if a["tsched"] == "prop" else tm
        gen = (ev[f"n32_T{t32}"] + ev[f"n48_T{t48}"]) / 2
        rows.append(dict(name=name, task=a["task"], recipe=f"inj{a['inject']}_{a['pos']}_{a['tsched']}",
                         gen=gen, cos=o["id"]["cos_all"], attn=o["id"]["attn_all"],
                         jac=o["id"]["jac_all"], cos24=o2["cos24"], jac24=o2["jac24"],
                         base24=o2["base_acc24"]))
    return rows


def report(rows, label):
    if len(rows) < 6:
        return
    gen = [r["gen"] for r in rows]
    print(f"\n[{label}] n={len(rows)}  gen range {min(gen):.2f}-{max(gen):.2f}")
    for m in ("cos", "attn", "jac", "cos24", "jac24"):
        v = [r[m] for r in rows]
        rho, p = spearmanr(v, gen)
        ctrl = [r["cos24" if m.endswith("24") else "cos"] for r in rows]
        pr = partial_spearman(v, gen, ctrl) if not m.startswith("cos") else float("nan")
        print(f"  {m:6s} rho={rho:+.3f} (p={p:.4f})  partial|cos={pr:+.3f}")


rows = load(sys.argv[1] if len(sys.argv) > 1 else "runs")
for task in ("parity", "carry"):
    report([r for r in rows if r["task"] == task], task)
# within-recipe (seed-only variance) subsets with gen spread
from collections import defaultdict
groups = defaultdict(list)
for r in rows:
    groups[(r["task"], r["recipe"])].append(r)
for (task, recipe), g in groups.items():
    gs = [r["gen"] for r in g]
    if max(gs) - min(gs) > 0.3:
        print(f"\nwithin-recipe {task}/{recipe}: gen={sorted(round(x,2) for x in gs)}")
        for m in ("cos", "jac", "jac24"):
            v = [r[m] for r in g]
            print(f"  {m:6s} {[round(x,3) for x in v]}  (gen order: {[round(r['gen'],2) for r in g]})")
