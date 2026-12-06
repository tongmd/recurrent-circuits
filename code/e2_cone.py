"""E2: causal cone — does the computation frontier causally structure damage?

For a solved batch at length n: record clean per-loop states; at grid points
(loop t, position i) replace h^t[:, i] with (a) the state of a DIFFERENT
input at the same (i, t) [resample], (b) matched-norm Gaussian noise
[control]; run the remaining loops; measure per-position damage
  D[t, i, j] = P(final label at j wrong | patch at (i, t)) - clean error.

Pre-registered signatures (frontier mechanism, frontier time tau(i)):
  - t << tau(i)  (before frontier reaches i): inert (state not yet load-bearing;
                  recomputable from injected input)
  - t ~ tau(i)..tau(j): damage cone over downstream positions j >= i
  - t >> tau(n)  (all computed): damage at j = i only (stored value corrupted,
                  downstream already holds its own results)
A decode-artifact tau predicts NO such t-structure.

Writes cone.json into the run dir.
"""

import argparse, json, os
import torch

from model import LoopedTransformer
from train2 import SCALES, make_gen, loops_for
from tau import loop_fn


@torch.no_grad()
def run_cone(rundir, n=32, batch=192, device="cuda",
             t_grid=None, i_grid=None, T_override=0):
    res = json.load(open(os.path.join(rundir, "result.json")))
    a = res["args"]
    sc = SCALES[a["scale"]]
    stream = bool(a.get("stream", 0))
    gen, vocab = make_gen(a["task"])
    model = LoopedTransformer(vocab, d=sc["d"], heads=sc["heads"],
                              layers=sc["layers"], pos=a.get("pos", "nope"),
                              inject=bool(a.get("inject", 1)) or stream).to(device)
    model.load_state_dict(torch.load(os.path.join(rundir, "model.pt"),
                                     map_location=device, weights_only=True))
    model.eval()
    T = T_override or (a["fixedT"] if a.get("fixedT")
                       else loops_for(a["tsched"], n, 0, a.get("tmul", 1.0)))
    inp, tgt = gen(batch, n, device, None)
    m = (tgt != -100)

    # clean unroll, storing states
    f = loop_fn(model, inp, stream_k=stream or None)
    e = model.embed(inp)
    h = torch.zeros_like(e) if stream else e * model.h0_scale
    states = [h]
    for k in range(T):
        h = f(h, k)
        states.append(h)
    clean_pred = model.head(model.ln_f(h)).argmax(-1)
    solved = ((clean_pred == tgt) | ~m).all(1)
    ns = int(solved.sum())
    if ns < 32:
        return {"error": f"only {ns} solved at n={n}"}
    perm = torch.randperm(batch, device=device)  # resample source pairing

    t_grid = t_grid or sorted(set([1, 2, 4, 6, 8, 12, 16, 24, T - 2]))
    t_grid = [t for t in t_grid if 0 < t < T]
    i_grid = i_grid or [2, 4, 8, 12, 16, 20, 24, 28]
    i_grid = [i for i in i_grid if i <= n]

    out = {"n": n, "T": T, "task": a["task"], "solved": ns,
           "t_grid": t_grid, "i_grid": i_grid, "damage": {}}
    for t in t_grid:
        for i in i_grid:
            for kind in ("resample", "noise"):
                hp = states[t].clone()
                if kind == "resample":
                    hp[:, i] = states[t][perm, i]
                else:
                    v = hp[:, i]
                    hp[:, i] = torch.randn_like(v) * v.norm(dim=-1, keepdim=True) \
                        / (v.shape[-1] ** 0.5)
                hh = hp
                for k in range(t, T):
                    hh = f(hh, k)
                pred = model.head(model.ln_f(hh)).argmax(-1)
                wrong = ((pred != tgt) & m)[solved].float().mean(0)  # per pos
                clean_wrong = ((clean_pred != tgt) & m)[solved].float().mean(0)
                dmg = (wrong - clean_wrong)[1:]  # drop BOS
                out["damage"][f"t{t}_i{i}_{kind}"] = \
                    [round(x, 3) for x in dmg.tolist()]
    with open(os.path.join(rundir, "cone.json"), "w") as fp:
        json.dump(out, fp)
    return out


def summarize(o):
    if "error" in o:
        print(o["error"]); return
    print(f"task={o['task']} n={o['n']} T={o['T']} solved={o['solved']}")
    for t in o["t_grid"]:
        row = []
        for i in o["i_grid"]:
            d = o["damage"].get(f"t{t}_i{i}_resample")
            if d is None:
                row.append("    -")
                continue
            self_d = d[i - 1]
            down = sum(x > 0.1 for x in d[i:])
            up = sum(x > 0.1 for x in d[:i - 1])
            row.append(f"{self_d:+.2f}/{down:2d}v/{up:2d}^")
        print(f"t={t:2d} " + " | ".join(row))
    print("cell = self-damage / #downstream positions hurt / #upstream hurt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rundir")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--T", type=int, default=0)
    args = p.parse_args()
    summarize(run_cone(args.rundir, n=args.n, T_override=args.T))
