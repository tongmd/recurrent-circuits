"""Generate paper data figures from analysis JSONs. Run on kiti."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})


def heat(ax, run, cell_n, title, vmax_t=None):
    fr = json.load(open(f"runs2/{run}/frontier.json"))
    cell = next(c for c in fr["cells"] if c["n"] == cell_n)
    hm = np.array(cell["heatmap"])
    if vmax_t:
        hm = hm[:vmax_t]
    ax.imshow(hm, aspect="auto", cmap="Blues", vmin=0, vmax=1,
              interpolation="nearest")
    ax.plot(np.array(cell["front"][:hm.shape[0]]) - 0.5,
            np.arange(hm.shape[0]), color="crimson", lw=1.2)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("position")
    ax.set_ylabel("loop $t$")


# --- Fig 2: frontier heatmaps
fig, axs = plt.subplots(1, 3, figsize=(9, 2.6), constrained_layout=True)
heat(axs[0], "s4_s_log_inj1_s1", 32, "S4, log-T trained ($v\\approx2.4$)", 20)
heat(axs[1], "a5v2_s_prop_hz_s0", 32, "A5, prop-T trained ($v=1.0$)", None)
heat(axs[2], "s4v4_s_tmul0.5_s1", 32, "S4, $T=n/2$ trained ($v\\approx2.1$)", 24)
fig.savefig("figs/frontier_heatmaps.png", bbox_inches="tight")
plt.close(fig)

# --- Fig 3: budget law scatter
pts = []  # (demand, v, label)
cfg = [("s4v4_s_tmul0.5_s", 2.0), ("s4v2_s_prop_s", 1.0),
       ("s4v4_s_tmul2.0_s", 0.5), ("a5v2_s_prop_hz_s", 1.0)]
for prefix, demand in cfg:
    for name in sorted(os.listdir("runs2")):
        if not name.startswith(prefix):
            continue
        fj = f"runs2/{name}/frontier.json"
        if not os.path.exists(fj):
            continue
        fr = json.load(open(fj))
        vs = [c["v"] for c in fr["cells"] if c.get("v")]
        if vs:
            pts.append((demand, float(np.median(vs)), prefix.split("_")[0]))
# log-T cell: demand at train nmax=32 is 32/8=4
for name in sorted(os.listdir("runs2")):
    if name.startswith("s4_s_log_inj1_s"):
        fj = f"runs2/{name}/frontier.json"
        if os.path.exists(fj):
            fr = json.load(open(fj))
            vs = [c["v"] for c in fr["cells"] if c.get("v")]
            if vs:
                pts.append((4.0, float(np.median(vs)), "s4-log"))
fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
seen = set()
for d, v, lab in pts:
    kw = dict(label=lab) if lab not in seen else {}
    seen.add(lab)
    col = {"s4v4": "tab:blue", "s4v2": "tab:blue", "a5v2": "tab:orange",
           "s4-log": "tab:red"}.get(lab, "gray")
    ax.scatter(d + np.random.uniform(-0.06, 0.06), v, s=18, alpha=0.75,
               color=col, **({"label": lab} if lab not in seen else {}))
xs = np.linspace(0.3, 4.5, 10)
ax.plot(xs, xs, "k--", lw=0.8, label="$v=$ demand $n/T$")
ax.set_xlabel("training budget demand  $n_{tr}/T_{tr}$")
ax.set_ylabel("measured frontier speed $v$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.legend(fontsize=6, frameon=False)
fig.savefig("figs/budget_law.png", bbox_inches="tight")
plt.close(fig)

# --- Fig 4: causal cones
def cone_panel(ax, run, title):
    o = json.load(open(f"runs2/{run}/cone.json"))
    tg, ig = o["t_grid"], o["i_grid"]
    M = np.zeros((len(tg), len(ig)))
    for a_, t in enumerate(tg):
        for b_, i in enumerate(ig):
            d = o["damage"].get(f"t{t}_i{i}_resample")
            M[a_, b_] = sum(x for x in d if x > 0.05) if d else 0
    im = ax.imshow(M, aspect="auto", cmap="Reds")
    ax.set_xticks(range(len(ig)), ig, fontsize=6)
    ax.set_yticks(range(len(tg)), tg, fontsize=6)
    ax.set_xlabel("patched position $i$")
    ax.set_ylabel("patched loop $t$")
    ax.set_title(title, fontsize=8)
    return im

fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
cone_panel(axs[0], "a5v2_s_prop_hz_s0", "A5 ($v=1$): total downstream damage")
im = cone_panel(axs[1], "s4_s_log_inj1_s1", "S4 ($v\\approx2.4$)")
fig.colorbar(im, ax=axs, shrink=0.8)
fig.savefig("figs/causal_cones.png", bbox_inches="tight")
plt.close(fig)

print("figs written:", os.listdir("figs"))
