"""Second-pass analysis: non-tautological skip metric + mid-OOD jacobian.

For each run, on n=24 (mid-OOD: beyond train 16, but where partial competence
exists), compute:

  skip_ret : step-skip retention conditional on base-correct examples.
             base acc measured per example (exact match); skip-t accuracy
             evaluated ONLY on base-correct examples; retention = mean over t.
             nan if < 8 base-correct examples (metric undefined, not zero).
  jac24    : jacobian probe alignment as in pass 1, at n=24.
  cos24    : hidden cosine at n=24 (control).

Writes analysis2.json. Larger batch (256) so the base-correct subset is
usable even at ~5% base accuracy.
"""

import json, os, sys
import torch
import torch.nn.functional as F

from tasks import TASKS, VOCAB_SIZE
from model import LoopedTransformer
from analyze import loop_fn, upper_offdiag_mean


def run_one(rundir, device="cuda", n=24, batch=256, probes=8):
    with open(os.path.join(rundir, "result.json")) as f:
        a = json.load(f)["args"]
    model = LoopedTransformer(VOCAB_SIZE, d=a["d"], layers=a["layers"],
                              pos=a["pos"], inject=bool(a["inject"])).to(device)
    model.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                     map_location=device))
    model.eval()
    gen = TASKS[a["task"]]
    T = n if a["tsched"] == "prop" else a["train_max_n"]
    g = torch.Generator(device=device).manual_seed(999)
    inp, tgt = gen(batch, n, device=device, generator=g)
    m = tgt != -100

    with torch.no_grad():
        logits, states, _ = model(inp, T, collect=True)
    correct = ((logits.argmax(-1) == tgt) | ~m).all(1)          # per-example
    base_acc = correct.float().mean().item()
    nc = int(correct.sum())

    e = model.embed(inp)
    mask = torch.triu(torch.ones(n + 1, n + 1, device=device, dtype=torch.bool), 1)
    f = loop_fn(model, e, mask)

    # skip retention on base-correct subset
    skip_ret = float("nan")
    if nc >= 8:
        rets = []
        with torch.no_grad():
            for t in range(T - 1):
                h = states[t + 1].clone()
                for _ in range(T - 1 - t):
                    h = f(h)
                lg = model.head(model.ln_f(h))
                ok = ((lg.argmax(-1) == tgt) | ~m).all(1)
                rets.append((ok & correct).float().sum().item() / nc)
        skip_ret = sum(rets) / len(rets)

    # jacobian alignment at n=24
    from torch.nn.attention import sdpa_kernel, SDPBackend
    us = [torch.randn_like(states[0]) for _ in range(probes)]
    us = [u / u.norm() for u in us]
    Jus = []
    with sdpa_kernel(SDPBackend.MATH):
        for t in range(T):
            h_t = states[t].clone().requires_grad_(True)
            rows = []
            for u in us:
                _, ju = torch.autograd.functional.jvp(f, (h_t,), (u,))
                rows.append(ju.detach().flatten())
            Jus.append(F.normalize(torch.stack(rows), dim=-1))
    JU = torch.stack(Jus)
    S_jac = torch.einsum("tpd,spd->ts", JU, JU) / probes

    H = torch.stack([s.flatten(1) for s in states[1:]])
    Hn = F.normalize(H, dim=-1)
    S_cos = torch.einsum("tbd,sbd->ts", Hn, Hn) / H.shape[1]

    out = {"n": n, "T": T, "base_acc24": base_acc, "n_correct": nc,
           "skip_ret24": skip_ret, "jac24": upper_offdiag_mean(S_jac),
           "cos24": upper_offdiag_mean(S_cos)}
    with open(os.path.join(rundir, "analysis2.json"), "w") as fp:
        json.dump(out, fp)
    return out


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
    for name in sorted(os.listdir(runs)):
        rd = os.path.join(runs, name)
        if not os.path.exists(os.path.join(rd, "model.pt")):
            continue
        if os.path.exists(os.path.join(rd, "analysis2.json")):
            continue
        try:
            o = run_one(rd)
            print("%s base24=%.3f nc=%d skip_ret=%.3f jac24=%.3f" % (
                name, o["base_acc24"], o["n_correct"],
                o["skip_ret24"], o["jac24"]), flush=True)
        except Exception as ex:
            print(name, "FAILED", repr(ex), flush=True)


if __name__ == "__main__":
    main()
