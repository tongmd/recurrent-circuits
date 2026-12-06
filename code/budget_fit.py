"""Budget law regression: v vs 1/tmul across all densified points, with CI.
Also renders budget_law_dense.png (log-log scatter + fit)."""
import json, os, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

pts = []  # (demand = 1/tmul, v_median_over_n, seed_vs)
GROUPS = [("s4v7_s_tmul0.33_s", 1/0.33), ("s4v7_s_tmul0.5" , 2.0),
          ("s4v7_s_tmul0.67_s", 1/0.67), ("s4v7_s_tmul0.75_s", 1/0.75),
          ("s4v7_s_tmul1.5_s", 1/1.5), ("s4v7_s_tmul2.0_s", 0.5),
          ("s4v7_s_tmul3.0_s", 1/3.0),
          ("s4v4_s_tmul0.25_s", 4.0), ("s4v4_s_tmul0.5_s", 2.0),
          ("s4v4_s_tmul2.0_s", 0.5), ("s4v2_s_prop_s", 1.0)]
per_demand = {}
for prefix, demand in GROUPS:
    for name in sorted(os.listdir("runs2")):
        if not name.startswith(prefix):
            continue
        fj = f"runs2/{name}/frontier.json"
        if not os.path.exists(fj):
            continue
        fr = json.load(open(fj))
        vs = [c["v"] for c in fr["cells"] if c.get("v") and c["n"] in (16, 32)]
        if vs:
            per_demand.setdefault(round(demand, 3), []).append(float(np.median(vs)))

xs, ys = [], []
for d, vlist in per_demand.items():
    for v in vlist:
        xs.append(d); ys.append(v)
lx, ly = np.log(xs), np.log(ys)
n = len(xs)
b, a = np.polyfit(lx, ly, 1)          # ly = b*lx + a  => v = e^a * demand^b
resid = ly - (b * lx + a)
se_b = math.sqrt((resid**2).sum() / (n - 2) / ((lx - lx.mean())**2).sum())
r2 = 1 - (resid**2).sum() / ((ly - ly.mean())**2).sum()
print(f"n_points={n}  exponent b={b:.3f} +/- {1.96*se_b:.3f} (95% CI)  "
      f"intercept e^a={math.exp(a):.3f}  R2={r2:.3f}")
print("per-demand medians:")
for d in sorted(per_demand):
    vl = per_demand[d]
    print(f"  demand {d:.2f}: v = {np.median(vl):.2f}  (n={len(vl)}, "
          f"pred {math.exp(a)*d**b:.2f})")

fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
for d in sorted(per_demand):
    vl = per_demand[d]
    ax.scatter([d]*len(vl), vl, s=16, alpha=0.6, color="tab:blue")
grid = np.linspace(min(xs)*0.9, max(xs)*1.1, 50)
ax.plot(grid, np.exp(a)*grid**b, "k-", lw=1,
        label=f"$v \\propto$ demand$^{{{b:.2f}}}$, $R^2$={r2:.2f}")
ax.plot(grid, grid, "r--", lw=0.7, label="$v=$ demand")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("training demand $n_{tr}/T_{tr}$")
ax.set_ylabel("frontier speed $v$")
ax.legend(fontsize=6, frameon=False)
fig.savefig("figs/budget_law_dense.png", dpi=200, bbox_inches="tight")
print("saved figs/budget_law_dense.png")

# halting curve figure
if os.path.exists("halting.json"):
    H = json.load(open("halting.json"))
    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    labels_done = set()
    for name, d in H.items():
        if "cells" not in d: continue
        for nkey, cell in d["cells"].items():
            n = int(nkey)
            for style, key in [("o","fixed"),("s","rule_s2"),("^","oracle")]:
                if key in cell:
                    lab = key if key not in labels_done else None
                    labels_done.add(key)
                    ax.scatter(cell[key]["T"], cell[key]["ptok"], s=14,
                               marker=style, alpha=0.6,
                               color={"fixed":"gray","rule_s2":"tab:blue","oracle":"tab:green"}[key],
                               label=lab)
    ax.set_xlabel("test-time loops $T$")
    ax.set_ylabel("per-token accuracy")
    ax.legend(fontsize=6, frameon=False, title="stopping rule", title_fontsize=6)
    fig.savefig("figs/halting.png", dpi=200, bbox_inches="tight")
    print("saved figs/halting.png")
