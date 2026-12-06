"""race2: leakage-free prediction race.

Predictors measured STRICTLY at n <= 32 (training max, in-distribution):
  v16, v32       : frontier speed at n=16, n=32
  v_consist      : -|v32 - v16| (speed consistency across ID lengths)
  tau_slope_id   : OLS slope of tau_max over n in {8,16,32} only
  front32        : frontier completion at n=32 under the schedule budget
  cos/jac/aa     : tail baselines at n=16 (unchanged, already ID)

Outcome measured STRICTLY at n in {64, 128} (OOD), schedule-matched T,
recomputed from checkpoints. Reported: tie-aware Spearman, partial | cos,
and threshold AUROC (gen > 0.5) for bimodal cells.
"""

import argparse, json, os, math
import torch
from scipy.stats import spearmanr

from race import quick_metrics, partial_spearman  # cos/jac/aa at n=16
from train2 import SCALES, make_gen, loops_for, evaluate
from model import LoopedTransformer
from tau import per_loop_labels, tau_from_labels


@torch.no_grad()
def id_head_metrics(rundir, device="cuda"):
    res = json.load(open(os.path.join(rundir, "result.json")))
    a = res["args"]
    if "scale" in a:
        sc = SCALES[a["scale"]]; heads = sc["heads"]
    else:
        sc = dict(d=a["d"], layers=a["layers"]); heads = 4
    gen, vocab = make_gen(a["task"])
    m = LoopedTransformer(vocab, d=sc["d"], heads=heads, layers=sc["layers"],
                          pos=a.get("pos", "nope"), inject=True).to(device)
    m.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                 map_location=device, weights_only=True))
    m.eval()
    tsched = a.get("tsched")

    def T_for(n):
        if tsched == "prop":
            return n
        if tsched in ("log", "fixed"):
            return loops_for(tsched, n, 0, a.get("tmul", 1.0))
        return n if a.get("tsched") == "prop" else a.get("train_max_n", 16)

    out = {}
    taus = {}
    fronts = {}
    for n in (8, 16, 32):
        T = max(int(T_for(n) * 1.5), T_for(n) + 4)   # small slack, ID lengths only
        inp, tgt = gen(256, n, device, None)
        mk = tgt != -100
        labels = per_loop_labels(m, inp, T, False)
        acc = ((labels == tgt.unsqueeze(0)) & mk.unsqueeze(0)).float().sum(1) \
            / mk.float().sum(0).clamp(min=1)
        acc = acc[:, 1:]
        # frontier curve
        front = []
        for t in range(acc.shape[0]):
            row = (acc[t] >= 0.9).tolist()
            p = 0
            while p < n and row[p]:
                p += 1
            front.append(p)
        fronts[n] = front
        ts = [t for t in range(1, len(front)) if front[t] > front[t - 1]]
        if len(ts) >= 2:
            t0, t1 = ts[0] - 1, ts[-1]
            out[f"v{n}"] = (front[t1] - front[t0]) / max(t1 - t0, 1)
        # tau on solved inputs
        correct = ((labels[-1] == tgt) | ~mk).all(1)
        if int(correct.sum()) >= 16:
            tau = tau_from_labels(labels.cpu())[correct.cpu()]
            taus[n] = tau.max(dim=1).values.float().median().item()
    if len(taus) >= 3:
        xs = sorted(taus)
        ys = [taus[x] for x in xs]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        out["tau_slope_id"] = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    if "v16" in out and "v32" in out:
        out["v_consist"] = -abs(out["v32"] - out["v16"])
    out["front32"] = fronts.get(32, [0])[-1] / 32 if 32 in fronts else None
    # OOD outcome: n in {64,128} only
    gens = []
    for ng in (64, 128):
        _, ptok = evaluate(m, gen, ng, T_for(ng), device, False, iters=2)
        gens.append(ptok)
    out["gen_ood"] = sum(gens) / len(gens)
    return out


def auroc(scores, labels):
    pairs = sorted(zip(scores, labels))
    pos = sum(labels); neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum = 0
    for r, (s, l) in enumerate(pairs, 1):
        if l:
            rank_sum += r
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="runs2:s4_s_log_inj1_s,runs2:a5v2_s_prop_hz_s,runs:parity_inj1_nope_prop_s")
    args = p.parse_args()
    allrows = {}
    for cell in args.cells.split(","):
        root, prefix = cell.split(":")
        rows = []
        for name in sorted(os.listdir(root)):
            if not name.startswith(prefix):
                continue
            rd = os.path.join(root, name)
            if not os.path.exists(os.path.join(rd, "model.pt")):
                continue
            try:
                r = id_head_metrics(rd)
                q = quick_metrics(rd)   # cos/jac/aa (n=16) — ignore its gen
                r.update({k: q[k] for k in ("cos_adj", "jac_adj", "aa")})
                r["name"] = name
                rows.append(r)
            except Exception as ex:
                print(name, "FAILED", repr(ex)[:80], flush=True)
        allrows[prefix] = rows
        genv = [r["gen_ood"] for r in rows]
        print(f"\n=== {cell} (n={len(rows)}) OOD gen: "
              f"{sorted(round(g,2) for g in genv)}")
        labels = [g > 0.5 for g in genv]
        for mkey in ("v16", "v32", "v_consist", "tau_slope_id", "front32",
                     "cos_adj", "jac_adj", "aa"):
            pairs = [(r[mkey], r["gen_ood"]) for r in rows
                     if r.get(mkey) is not None
                     and not (isinstance(r[mkey], float) and math.isnan(r[mkey]))]
            if len(pairs) < 8:
                print(f"  {mkey:12s} n={len(pairs)} (insufficient)")
                continue
            x, y = zip(*pairs)
            rho, pv = spearmanr(x, y)
            ctrl = [r["cos_adj"] for r in rows if r.get(mkey) is not None
                    and not (isinstance(r[mkey], float) and math.isnan(r[mkey]))][:len(x)]
            pr = partial_spearman(x, y, ctrl) if mkey != "cos_adj" else float("nan")
            lab = [g > 0.5 for _, g in pairs]
            au = auroc(list(x), lab)
            print(f"  {mkey:12s} n={len(pairs)} rho={rho:+.3f} (p={pv:.4f}) "
                  f"partial|cos={pr:+.3f} AUROC={au:.2f}")
    with open("race2_results.json", "w") as f:
        json.dump(allrows, f, default=str)


if __name__ == "__main__":
    main()
