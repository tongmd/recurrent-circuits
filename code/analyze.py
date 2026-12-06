"""KG2 per-model analysis: four cross-step similarity metrics + generalization.

For each trained run, on fixed eval batches (in-distribution n=16 and OOD n=32):

  (a) cosine    : cross-step hidden-state cosine similarity matrix S_cos[t,t']
  (b) attn      : cross-step attention-pattern similarity (1 - normalized
                  Frobenius distance), averaged over layers/heads -> S_attn[t,t']
  (c) jacobian  : local-linearization alignment. For random probe directions u,
                  J_t u via jvp of one loop application at state h^t; metric =
                  E_u[cos(J_t u, J_t' u)] -> S_jac[t,t']
  (d) skip      : step-skip patching. acc when starting the remaining T-1-t
                  loops from h^{t+1} instead of h^t (skips one loop application).

Interventional metrics (c,d) vs observational (a,b): the KG2 question is
whether (c,d) dissociate from (a) anywhere in the recipe population.

Writes analysis.json into each run dir.
"""

import argparse, json, os
import torch
import torch.nn.functional as F

from tasks import TASKS, VOCAB_SIZE
from model import LoopedTransformer


def loop_fn(model, e, mask):
    """One loop application as a pure function of h (e frozen)."""
    def f(h):
        if model.inject:
            h = model.adapter(torch.cat([h, e], dim=-1))
        for blk in model.blocks:
            h, _ = blk(h, mask)
        return h
    return f


@torch.no_grad()
def collect(model, inp, T):
    logits, states, attns = model(inp, T, collect=True)
    return logits, states, attns


def upper_offdiag_mean(S):
    T = S.shape[0]
    if T < 2:
        return float("nan")
    iu = torch.triu_indices(T, T, offset=1)
    return S[iu[0], iu[1]].mean().item()


def adjacent_mean(S):
    T = S.shape[0]
    return torch.tensor([S[t, t + 1] for t in range(T - 1)]).mean().item()


def analyze_run(rundir, device="cuda", n_id=16, n_ood=32, batch=64, probes=8):
    with open(os.path.join(rundir, "result.json")) as f:
        res = json.load(f)
    a = res["args"]
    model = LoopedTransformer(VOCAB_SIZE, d=a["d"], layers=a["layers"],
                              pos=a["pos"], inject=bool(a["inject"])).to(device)
    model.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                     map_location=device))
    model.eval()
    gen = TASKS[a["task"]]
    out = {"args": a, "evals": res["evals"]}

    for tag, n in [("id", n_id), ("ood", n_ood)]:
        T = n if a["tsched"] == "prop" else a["train_max_n"]
        g = torch.Generator(device=device).manual_seed(1234)
        inp, tgt = gen(batch, n, device=device, generator=g)
        logits, states, attns = collect(model, inp, T)
        m = tgt != -100
        base_acc = (((logits.argmax(-1) == tgt) | ~m).all(1)).float().mean().item()

        # (a) hidden cosine: flatten (B,N,d) per step
        H = torch.stack([s.flatten(1) for s in states[1:]])          # T x B x (N*d)
        Hn = F.normalize(H, dim=-1)
        S_cos = torch.einsum("tbd,sbd->ts", Hn, Hn) / H.shape[1]

        # (b) attention similarity: per step, flatten (L,B,heads,N,N) fully
        A = torch.stack([F.normalize(torch.stack(sa).flatten(), dim=0)
                         for sa in attns])                           # T x (L*B*h*N*N)
        S_attn = A @ A.T

        # (c) jacobian probe alignment (math SDPA: jvp needs double-backward)
        from torch.nn.attention import sdpa_kernel, SDPBackend
        e = model.embed(inp)
        mask = torch.triu(torch.ones(n + 1, n + 1, device=device, dtype=torch.bool), 1)
        f = loop_fn(model, e, mask)
        us = [torch.randn_like(states[0]) for _ in range(probes)]
        us = [u / u.norm() for u in us]
        Jus = []  # T x probes x flat
        with sdpa_kernel(SDPBackend.MATH):
            for t in range(T):
                h_t = states[t].clone().requires_grad_(True)
                rows = []
                for u in us:
                    _, ju = torch.autograd.functional.jvp(f, (h_t,), (u,))
                    rows.append(ju.detach().flatten())
                Jus.append(F.normalize(torch.stack(rows), dim=-1))
        JU = torch.stack(Jus)                                        # T x P x D
        S_jac = torch.einsum("tpd,spd->ts", JU, JU) / probes

        # (d) step-skip patching: start remaining loops from h^{t+1}
        skip_accs = []
        with torch.no_grad():
            for t in range(T - 1):
                h = states[t + 1].clone()
                for _ in range(T - 1 - t):   # remaining loops after skipping step t
                    h = f(h)
                lg = model.head(model.ln_f(h))
                acc = (((lg.argmax(-1) == tgt) | ~m).all(1)).float().mean().item()
                skip_accs.append(acc)

        out[tag] = {
            "base_acc": base_acc, "T": T,
            "cos_adj": adjacent_mean(S_cos), "cos_all": upper_offdiag_mean(S_cos),
            "attn_adj": adjacent_mean(S_attn), "attn_all": upper_offdiag_mean(S_attn),
            "jac_adj": adjacent_mean(S_jac), "jac_all": upper_offdiag_mean(S_jac),
            "skip_acc": skip_accs,
            "skip_acc_mean": sum(skip_accs) / max(len(skip_accs), 1),
            "S_cos": S_cos.tolist(), "S_attn": S_attn.tolist(),
            "S_jac": S_jac.tolist(),
        }
    with open(os.path.join(rundir, "analysis.json"), "w") as fp:
        json.dump(out, fp)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--only", default=None, help="substring filter")
    args = p.parse_args()
    for name in sorted(os.listdir(args.runs)):
        rd = os.path.join(args.runs, name)
        if not os.path.exists(os.path.join(rd, "model.pt")):
            continue
        if args.only and args.only not in name:
            continue
        if os.path.exists(os.path.join(rd, "analysis.json")):
            continue
        try:
            o = analyze_run(rd)
            print(name, "id_acc=%.3f ood_acc=%.3f cos=%.3f jac=%.3f" % (
                o["id"]["base_acc"], o["ood"]["base_acc"],
                o["id"]["cos_all"], o["id"]["jac_all"]), flush=True)
        except Exception as ex:
            print(name, "FAILED", repr(ex), flush=True)


if __name__ == "__main__":
    main()
