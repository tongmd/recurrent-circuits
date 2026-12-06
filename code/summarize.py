"""Population-level KG1/KG2 summary.

KG1: does the recipe grid produce variance in length generalization?
     -> table of gen score (acc at n=32/48 with algorithm-matched T) by recipe.
KG1 PASS iff both tails populated: >=8 runs with gen>0.9 and >=8 with gen<0.5.

KG2: do interventional metrics dissociate from hidden cosine?
     -> Spearman corr of each metric vs gen score across the population,
        plus partial correlation of jac/skip given cos,
        plus scatter listing of (cos_all, jac_all, skip_mean, gen) per run.
KG2 PASS iff |partial corr| of at least one interventional metric > 0.3
     with sign consistent across tasks, i.e. metric carries signal beyond cos.
"""

import json, os, sys
import math


def spearman(x, y):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for i, idx in enumerate(s):
            r[idx] = i
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def partial_spearman(x, y, z):
    """corr(x,y | z) via residual ranks (approximate)."""
    rxy = spearman(x, y); rxz = spearman(x, z); ryz = spearman(y, z)
    den = math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return (rxy - rxz * ryz) / den if den > 1e-9 else float("nan")


def main(runs="runs"):
    rows = []
    for name in sorted(os.listdir(runs)):
        p = os.path.join(runs, name, "analysis.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            o = json.load(f)
        a = o["args"]
        ev = o["evals"]
        # gen score: mean of algorithm-matched-T accuracies at n in {32,48}
        keys = [k for k in ev if k.startswith(("n32_", "n48_"))]
        # algorithm-matched: T == n for prop, T == train_max for fixed
        tm = a["train_max_n"]
        want = {f"n32_T{32 if a['tsched']=='prop' else tm}",
                f"n48_T{48 if a['tsched']=='prop' else tm}"}
        gen = sum(ev[k] for k in want if k in ev) / max(len(want & set(ev)), 1)
        rows.append({
            "name": name, "task": a["task"], "inject": a["inject"],
            "pos": a["pos"], "tsched": a["tsched"], "seed": a["seed"],
            "id_acc": o["id"]["base_acc"], "gen": gen,
            "cos": o["id"]["cos_all"], "attn": o["id"]["attn_all"],
            "jac": o["id"]["jac_all"], "skip": o["id"]["skip_acc_mean"],
            "cos_o": o["ood"]["cos_all"], "jac_o": o["ood"]["jac_all"],
            "skip_o": o["ood"]["skip_acc_mean"],
        })

    print(f"{len(rows)} runs analyzed\n")
    print(f"{'run':44s} {'id':>5s} {'gen':>5s} {'cos':>7s} {'attn':>7s} {'jac':>7s} {'skip':>7s} {'cos_o':>7s} {'jac_o':>7s} {'skip_o':>7s}")
    for r in rows:
        print(f"{r['name']:44s} {r['id_acc']:5.2f} {r['gen']:5.2f} "
              f"{r['cos']:7.4f} {r['attn']:7.4f} {r['jac']:7.4f} {r['skip']:7.4f} "
              f"{r['cos_o']:7.4f} {r['jac_o']:7.4f} {r['skip_o']:7.4f}")

    # KG1
    hi = [r for r in rows if r["gen"] > 0.9]
    lo = [r for r in rows if r["gen"] < 0.5]
    print(f"\nKG1: {len(hi)} generalizers (>0.9), {len(lo)} non-generalizers (<0.5) "
          f"of {len(rows)} -> {'PASS' if len(hi) >= 8 and len(lo) >= 8 else 'FAIL'}")

    # KG2 per task
    for task in ("parity", "carry"):
        sub = [r for r in rows if r["task"] == task and not math.isnan(r["jac"])]
        if len(sub) < 8:
            continue
        gen = [r["gen"] for r in sub]
        print(f"\nKG2 [{task}] n={len(sub)}")
        for m in ("cos", "attn", "jac", "skip", "cos_o", "jac_o", "skip_o"):
            v = [r[m] for r in sub]
            rho = spearman(v, gen)
            ctrl = [r["cos_o" if m.endswith("_o") else "cos"] for r in sub]
            pr = partial_spearman(v, gen, ctrl) if m not in ("cos", "cos_o") else float("nan")
            print(f"  {m:7s} rho(gen)={rho:+.3f}  partial|cos={pr:+.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
