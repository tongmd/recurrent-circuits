"""E3 race: which in-distribution metrics predict length generalization?

Per cell (recipe with >=12 seeds), per model:
  gen        : mean ptok at n in {32,64} with schedule-matched T (outcome)
  tau_slope  : d tau_max / dn (head instrument, from tau.json)
  v          : frontier speed at n=16 (frontier.json)
  uniformity : front_final(n=64) / 64 (frontier extrapolation)
  cos_adj    : mean adjacent-loop hidden cosine at n=16 (tail baseline)
  jac_adj    : adjacent-loop Jacobian probe alignment (tail baseline)
  aa         : asymptotic alignment — output agreement between standard init
               and noise init at matched T, n=16 (Anil et al. path indep.)

Race: tie-aware Spearman rho(metric, gen) + partial rho | cos_adj.
Head metrics must beat tail metrics to support the paper's claim.
"""

import argparse, json, os, math
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from model import LoopedTransformer
from train2 import SCALES, make_gen, loops_for
from tau import loop_fn


@torch.no_grad()
def quick_metrics(rundir, device="cuda", n=16, batch=128, probes=4):
    res = json.load(open(os.path.join(rundir, "result.json")))
    a = res["args"]
    if "scale" in a:
        sc = SCALES[a["scale"]]; heads = sc["heads"]
    else:
        sc = dict(d=a["d"], layers=a["layers"]); heads = 4
    gen, vocab = make_gen(a["task"])
    model = LoopedTransformer(vocab, d=sc["d"], heads=heads,
                              layers=sc["layers"], pos=a.get("pos", "nope"),
                              inject=bool(a.get("inject", 1))).to(device)
    model.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                     map_location=device, weights_only=True))
    model.eval()
    tsched = a.get("tsched")
    T = n if tsched == "prop" else (
        loops_for(tsched, n) if tsched in ("log", "fixed") else
        (n if a.get("tsched") == "prop" else a.get("train_max_n", 16)))
    inp, tgt = gen(batch, n, device, None)
    f = loop_fn(model, inp)
    e = model.embed(inp)
    h = e * model.h0_scale
    states = [h]
    for k in range(T):
        h = f(h, k)
        states.append(h)
    # cos_adj
    cos = []
    for t in range(1, T):
        cos.append(F.cosine_similarity(states[t].flatten(1),
                                       states[t + 1].flatten(1), dim=1).mean())
    cos_adj = torch.stack(cos).mean().item()
    # jac_adj via jvp probes on adjacent loops
    from torch.nn.attention import sdpa_kernel, SDPBackend
    us = [torch.randn_like(states[0]) for _ in range(probes)]
    us = [u / u.norm() for u in us]
    jaligns = []
    fk = lambda hh: f(hh, 0)
    with sdpa_kernel(SDPBackend.MATH):
        prev = None
        for t in range(0, T, max(T // 6, 1)):
            h_t = states[t].clone().requires_grad_(True)
            rows = []
            for u in us:
                _, ju = torch.autograd.functional.jvp(fk, (h_t,), (u,))
                rows.append(F.normalize(ju.detach().flatten(), dim=0))
            cur = torch.stack(rows)
            if prev is not None:
                jaligns.append((prev * cur).sum(-1).mean())
            prev = cur
    jac_adj = torch.stack(jaligns).mean().item() if jaligns else float("nan")
    # AA: noise init vs standard init output agreement
    hn = torch.randn_like(states[0]) * states[0].norm(dim=-1, keepdim=True) \
        / (states[0].shape[-1] ** 0.5)
    for k in range(T):
        hn = f(hn, k)
    la = model.head(model.ln_f(states[-1])).argmax(-1)
    lb = model.head(model.ln_f(hn)).argmax(-1)
    m = (tgt != -100)
    aa = ((la == lb) & m).float().sum().item() / m.sum().item()
    # uniform gen outcome: ptok at n in {32,64}, schedule-matched T
    from train2 import evaluate
    gens = []
    for ng in (32, 64):
        Tg = ng if tsched == "prop" else (
            loops_for(tsched, ng, 0, a.get("tmul", 1.0))
            if tsched in ("log", "fixed", "prop") else a.get("train_max_n", 16))
        _, ptok = evaluate(model, gen, ng, Tg, device, False, iters=2)
        gens.append(ptok)
    return dict(cos_adj=cos_adj, jac_adj=jac_adj, aa=aa,
                gen=sum(gens) / len(gens))


def gen_score(res):
    a, ev = res["args"], res["evals"]
    if "scale" not in a:   # pilot trainer format
        tm = a["train_max_n"]
        keys = [f"n32_T{32 if a['tsched']=='prop' else tm}",
                f"n48_T{48 if a['tsched']=='prop' else tm}"]
        vals = [ev[k] for k in keys if k in ev]
        return sum(vals) / len(vals)
    vals = []
    for n in (32, 64):
        T = n if a["tsched"] == "prop" else loops_for(a["tsched"], n, 0,
                                                      a.get("tmul", 1.0))
        k = f"n{n}_T{T}_ptok"
        if k in ev:
            vals.append(ev[k])
        elif f"n{n}_T{T}" in ev:
            vals.append(ev[f"n{n}_T{T}"])
    return sum(vals) / max(len(vals), 1)


def collect_cell(runs_root, prefix):
    rows = []
    for name in sorted(os.listdir(runs_root)):
        if not name.startswith(prefix):
            continue
        rd = os.path.join(runs_root, name)
        if not os.path.exists(os.path.join(rd, "result.json")):
            continue
        row = {"name": name}
        tj = os.path.join(rd, "tau.json")
        if os.path.exists(tj):
            t = json.load(open(tj))
            row["tau_slope"] = t.get("tau_slope_n")
            row["tau_slope_log"] = t.get("tau_slope_log2")
        fj = os.path.join(rd, "frontier.json")
        if os.path.exists(fj):
            fr = json.load(open(fj))
            for c in fr["cells"]:
                if c["n"] == 16 and c.get("v") is not None:
                    row["v"] = c["v"]
                if c["n"] == 64:
                    row["uniformity"] = c["front"][-1] / 64 if c.get("front") else None
        try:
            row.update(quick_metrics(rd))
        except Exception as ex:
            row["metric_err"] = repr(ex)[:80]
        rows.append(row)
    return rows


def partial_spearman(x, y, z):
    import numpy as np
    rxy = spearmanr(x, y).statistic
    rxz = spearmanr(x, z).statistic
    ryz = spearmanr(y, z).statistic
    den = math.sqrt((1 - rxz**2) * (1 - ryz**2))
    return (rxy - rxz * ryz) / den if den > 1e-9 else float("nan")


def race(rows, label):
    rows = [r for r in rows if r.get("gen") is not None
            and r.get("cos_adj") is not None]
    print(f"\n=== {label} (n={len(rows)}) gen: "
          f"{sorted(round(r['gen'],2) for r in rows)}")
    metrics = ["tau_slope", "v", "uniformity", "cos_adj", "jac_adj", "aa"]
    genv = [r["gen"] for r in rows]
    for m in metrics:
        pairs = [(r[m], r["gen"]) for r in rows
                 if r.get(m) is not None and not (isinstance(r.get(m), float)
                                                  and math.isnan(r[m]))]
        if len(pairs) < 8:
            print(f"  {m:11s} n={len(pairs)} (insufficient)")
            continue
        x, y = zip(*pairs)
        rho, p = spearmanr(x, y)
        ctrl = [r["cos_adj"] for r in rows if r.get(m) is not None
                and not (isinstance(r.get(m), float) and math.isnan(r[m]))]
        if len(ctrl) != len(x):
            ctrl = ctrl[:len(x)]
        pr = partial_spearman(x, y, ctrl) if m != "cos_adj" else float("nan")
        print(f"  {m:11s} n={len(pairs)} rho={rho:+.3f} (p={p:.4f}) "
              f"partial|cos={pr:+.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="runs2:s4_s_log_inj1_s,runs2:a5v2_s_prop_hz_s,runs:parity_inj1_nope_prop_s")
    args = p.parse_args()
    all_rows = {}
    for cell in args.cells.split(","):
        root, prefix = cell.split(":")
        rows = collect_cell(root, prefix)
        all_rows[prefix] = rows
        race(rows, cell)
    with open("race_results.json", "w") as fp:
        json.dump(all_rows, fp, default=str)
