"""Do-now battery: three experiments closing the survey's gaps.

E-A (transplant): frontier-state transplant across inputs. Run input A,
  splice its states at positions 1..f (f = frontier at loop t) into input
  B's run at loop t, continue. Hybrid ground truth for j>f:
  p_j = pA_f o (b_{f+1} o ... o b_j); positions <=f scored against A.
  Linked prediction: sticks in store-once models (S4-log), gets repaired
  back toward B in the self-healing A5 star.

E-B (module cones): split each loop into attention and MLP contributions;
  resample-patch each separately at (position i, loop t); compare damage.
  Question: which module carries the frontier advance (routing vs compute).

E-C (Hase smearing): localize FFN weight rows by gradient x activation at
  the loops where a target position band is being solved; perturb those
  rows in WEIGHT space; measure per-loop damage. Weight tying predicts
  smearing across every loop that invokes the computation, i.e.
  activation-space localization cannot inform weight-space editing --
  the Hase dissociation as a theorem, with its measured signature.
"""

import argparse, json, os
import torch
import torch.nn.functional as F

from model import LoopedTransformer
from train2 import SCALES, make_gen, loops_for
from groups import group_table, ELT0
from tau import per_loop_labels


def load(rundir, device="cuda"):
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
    return m, gen, a


def unroll(model, inp, T, h=None, start=0, interv=None):
    """Manual unroll with optional module-level intervention.
    interv = (loop_t, pos_i, module, replacement) with module in
    {'attn','mlp','state'}; replacement applied at that loop."""
    e = model.embed(inp)
    N = inp.shape[1]
    mask = torch.triu(torch.ones(N, N, device=inp.device, dtype=torch.bool), 1)
    if h is None:
        h = e * model.h0_scale
    for k in range(start, T):
        if interv and interv[0] == k and interv[2] == "state":
            h = h.clone(); h[:, interv[1]] = interv[3]
        h = model.adapter(torch.cat([h, e], dim=-1))
        for bi, blk in enumerate(model.blocks):
            x = blk.ln1(h)
            a_out, _ = blk.attn(x, x, x, attn_mask=mask, need_weights=False)
            if interv and interv[0] == k and interv[2] == f"attn{bi}":
                a_out = a_out.clone(); a_out[:, interv[1]] = interv[3][:, interv[1]]
            h = h + a_out
            m_out = blk.mlp(blk.ln2(h))
            if interv and interv[0] == k and interv[2] == f"mlp{bi}":
                m_out = m_out.clone(); m_out[:, interv[1]] = interv[3][:, interv[1]]
            h = h + m_out
    return h


def decode(model, h):
    return model.head(model.ln_f(h)).argmax(-1)


# ---------------------------------------------------------------- E-A
@torch.no_grad()
def transplant(rundir, v, n=32, batch=192, device="cuda", T_override=0):
    m, gen, a = load(rundir, device)
    task = a["task"]
    tab = group_table(task).to(device)
    V = tab.shape[0]
    T = T_override or (n if a["tsched"] == "prop" else loops_for(a["tsched"], n))
    A_inp, A_tgt = gen(batch, n, device, None)
    B_inp, B_tgt = gen(batch, n, device, None)
    mk = A_tgt != -100
    # clean states of A and B at each loop (state AFTER loop k)
    def states_of(inp):
        e = m.embed(inp); h = e * m.h0_scale
        out = [h]
        N = inp.shape[1]
        mask = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), 1)
        for k in range(T):
            h2 = m.adapter(torch.cat([h, e], dim=-1))
            for blk in m.blocks:
                x = blk.ln1(h2)
                ao, _ = blk.attn(x, x, x, attn_mask=mask, need_weights=False)
                h2 = h2 + ao
                h2 = h2 + blk.mlp(blk.ln2(h2))
            h = h2
            out.append(h)
        return out
    SA, SB = states_of(A_inp), states_of(B_inp)
    solvedA = ((decode(m, SA[-1]) == A_tgt) | ~mk).all(1)
    solvedB = ((decode(m, SB[-1]) == B_tgt) | ~mk).all(1)
    ok = solvedA & solvedB
    results = {}
    for t in (8, 16, 24):
        if t >= T: continue
        f = max(1, min(int(v * t), n - 2))     # frontier position at loop t
        h = SB[t].clone()
        h[:, 1:f + 1] = SA[t][:, 1:f + 1]      # splice A prefix states
        hf = unroll(m, B_inp, T, h=h, start=t)
        pred = decode(m, hf)
        # hybrid truth: j<=f -> A products; j>f -> pA_f o (b_{f+1..j})
        gA = A_inp[:, 1:] - ELT0; gB = B_inp[:, 1:] - ELT0
        pA = A_tgt[:, 1:] - ELT0
        flat = tab.reshape(-1)
        q = gB[:, f].clone()
        hyb = torch.zeros_like(gB)
        hyb[:, :f] = pA[:, :f]
        cur = flat[pA[:, f - 1] * V + gB[:, f]]
        hyb[:, f] = cur
        for j in range(f + 1, n):
            cur = flat[cur * V + gB[:, j]]
            hyb[:, j] = cur
        hybrid_tgt = hyb + ELT0
        pre = (pred[:, 1:f + 1] == (pA[:, :f] + ELT0))[ok].float().mean().item()
        post = (pred[:, f + 1:] == hybrid_tgt[:, f:])[ok].float().mean().item()
        # repair alternative: did prefix revert to B's own products?
        pB = B_tgt[:, 1:] - ELT0
        rev = (pred[:, 1:f + 1] == (pB[:, :f] + ELT0))[ok].float().mean().item()
        results[f"t{t}_f{f}"] = {"prefix_keepA": round(pre, 3),
                                 "suffix_hybrid": round(post, 3),
                                 "prefix_revertB": round(rev, 3)}
    return results


# ---------------------------------------------------------------- E-B
@torch.no_grad()
def module_cone(rundir, n=32, T_override=0, device="cuda", batch=192):
    m, gen, a = load(rundir, device)
    T = T_override or (n if a["tsched"] == "prop" else loops_for(a["tsched"], n))
    inp, tgt = gen(batch, n, device, None)
    mk = tgt != -100
    clean = unroll(m, inp, T)
    cp = decode(m, clean)
    solved = ((cp == tgt) | ~mk).all(1)
    if int(solved.sum()) < 24:
        return {"error": "too few solved"}
    perm = torch.randperm(batch, device=device)
    # donor activations: recompute per intervention by resampling other input's
    # module output at the same (i, t): approximate with donor = permuted batch
    out = {}
    for t in (4, 8, 12):
        if t >= T: continue
        for i in (8, 16, 24):
            if i > n: continue
            for mod in ("attn0", "mlp0", "attn1", "mlp1"):
                # build replacement: run donor batch to loop t, capture module out
                # cheap approx: use clean batch permuted as donor for module output
                # capture donor module output at (t) by hooking a fresh unroll
                cap = {}
                def cap_unroll():
                    e = m.embed(inp[perm]); h = e * m.h0_scale
                    N = inp.shape[1]
                    mask = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), 1)
                    for k in range(T):
                        h = m.adapter(torch.cat([h, e], dim=-1))
                        for bi, blk in enumerate(m.blocks):
                            x = blk.ln1(h)
                            ao, _ = blk.attn(x, x, x, attn_mask=mask, need_weights=False)
                            if k == t and f"attn{bi}" == mod: cap["v"] = ao
                            h = h + ao
                            mo = blk.mlp(blk.ln2(h))
                            if k == t and f"mlp{bi}" == mod: cap["v"] = mo
                            h = h + mo
                        if k == t: return
                cap_unroll()
                hf = unroll(m, inp, T, interv=(t, i, mod, cap["v"]))
                pred = decode(m, hf)
                wrong = ((pred != tgt) & mk)[solved].float().mean(0)[1:]
                cw = ((cp != tgt) & mk)[solved].float().mean(0)[1:]
                dmg = (wrong - cw)
                out[f"t{t}_i{i}_{mod}"] = {
                    "self": round(dmg[i - 1].item(), 3),
                    "down": int((dmg[i:] > 0.1).sum().item()),
                    "total": round(dmg.clamp(min=0).sum().item(), 2)}
    return out


# ---------------------------------------------------------------- E-C
def hase_smear(rundir, n=32, device="cuda", batch=128, topk=256, scale=1.5):
    m, gen, a = load(rundir, device)
    T = n if a["tsched"] == "prop" else loops_for(a["tsched"], n)
    inp, tgt = gen(batch, n, device, None)
    mk = tgt != -100
    # localization: grad x weight for FFN rows, loss restricted to a mid band
    band = (12, 20)   # positions solved around mid loops
    t_star_lo = band[0]; t_star_hi = band[1]
    m.zero_grad()
    logits = m(inp, T)
    tgt_band = tgt.clone(); tgt_band[:, :band[0]] = -100; tgt_band[:, band[1]:] = -100
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           tgt_band.reshape(-1), ignore_index=-100)
    loss.backward()
    W = m.blocks[0].mlp[0].weight            # first FFN, block 0
    score = (W.grad * W).abs().sum(1)        # per-row importance
    rows = torch.topk(score, topk).indices
    with torch.no_grad():
        pre = per_loop_labels(m, inp, T, False)
        base_acc = [(((pre[k] == tgt) & mk).float().sum() / mk.sum()).item()
                    for k in range(T)]
        Wsave = W[rows].clone()
        W[rows] += torch.randn_like(W[rows]) * W[rows].std() * scale
        post = per_loop_labels(m, inp, T, False)
        pert_acc = [(((post[k] == tgt) & mk).float().sum() / mk.sum()).item()
                    for k in range(T)]
        W[rows] = Wsave
    dmg = [round(b - p, 3) for b, p in zip(base_acc, pert_acc)]
    return {"band_targeted": band, "per_loop_damage": dmg,
            "damage_inside_band_loops": round(sum(dmg[band[0]:band[1]]) /
                                              max(band[1] - band[0], 1), 3),
            "damage_outside": round((sum(dmg[:band[0]]) + sum(dmg[band[1]:])) /
                                    max(T - (band[1] - band[0]), 1), 3)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=["transplant", "module", "hase"])
    p.add_argument("rundir")
    p.add_argument("--v", type=float, default=1.0)
    p.add_argument("--T", type=int, default=0)
    args = p.parse_args()
    if args.exp == "transplant":
        r = transplant(args.rundir, args.v, T_override=args.T)
    elif args.exp == "module":
        r = module_cone(args.rundir, T_override=args.T)
    else:
        r = hase_smear(args.rundir)
    print(json.dumps(r, indent=1))
