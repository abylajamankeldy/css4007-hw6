"""Draw the pictures used in SUBMISSION.md (run: python make_figures.py -> figures/*.png).

Uses only the solver in gridworld.py and the CSV files written by part_b_frozenlake.py and part_c.py.
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from gridworld import GridWorld, load_config, ACTIONS

OUT = "figures/"
COL = {".": "#FFFFFF", "S": "#FFFFFF", "M": "#D9B98F", "I": "#BFE0F5", "G": "#9ED9A9",
       "H": "#F2A3A3", "#": "#555555", "D": "#F0DE9C", "W": "#8FB7E8"}
NAME = {".": "floor −1", "S": "start", "M": "mud −3", "I": "ice −1", "G": "goal +10",
        "H": "hole −10", "#": "wall", "D": "sand −2", "W": "water −5"}
ARROW = {"up": "↑", "right": "→", "down": "↓", "left": "←"}
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})

cfg = load_config()
paper = GridWorld(cfg["paper_map"], cfg["tiles"], cfg["discount"])
ext = GridWorld(cfg["extended_map"], cfg["tiles"], cfg["discount"])


def draw_grid(ax, rows, values=None, policy=None, title="", highlight=(), labels=True, path=()):
    n_r, n_c = len(rows), len(rows[0])
    for r in range(n_r):
        for c in range(n_c):
            ch = rows[r][c]
            y = n_r - 1 - r
            ax.add_patch(Rectangle((c, y), 1, 1, facecolor=COL[ch], edgecolor="#333", lw=1.2))
            if (r + 1, c + 1) in path:
                ax.add_patch(Rectangle((c + 0.04, y + 0.04), 0.92, 0.92, fill=False, edgecolor="#2F6FE0", lw=3))
            if (r + 1, c + 1) in highlight:
                ax.add_patch(Rectangle((c + 0.04, y + 0.04), 0.92, 0.92, fill=False, edgecolor="#E8730C", lw=4))
            if ch == "#":
                continue
            if labels:
                ax.text(c + 0.06, y + 0.9, f"({r+1},{c+1}) {NAME[ch]}", fontsize=8, va="top", color="#333")
            if values is not None and (r + 1, c + 1) in values:
                v = values[(r + 1, c + 1)]
                ax.text(c + 0.5, y + 0.45, (f"{v:.3f}".rstrip("0").rstrip(".") or "0"), ha="center", va="center",
                        fontsize=13, fontweight="bold")
            if policy is not None and (r + 1, c + 1) in policy:
                ax.text(c + 0.86, y + 0.1, ARROW[policy[(r + 1, c + 1)]], ha="center", va="bottom",
                        fontsize=20, color="#2F6FE0", fontweight="bold")
    ax.set_xlim(0, n_c); ax.set_ylim(0, n_r); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")


# 1 — the map and the ice rule
fig, ax = plt.subplots(figsize=(7.2, 4.6))
draw_grid(ax, cfg["paper_map"], title="Paper map: reward of the tile you ENTER, γ = 0.9")
cx, cy = 2.5, 1.5                       # ice tile (2,3)
for (dx, dy, p, col) in [(0, 0.95, "0.8", "#1F9D55"), (-0.95, 0, "0.1", "#E8730C"), (0.95, 0, "0.1", "#C93C3C")]:
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + dx, cy + dy), arrowstyle="-|>", mutation_scale=18, lw=2.4, color=col))
    ax.text(cx + dx * 0.55 + (0.12 if dx == 0 else 0), cy + dy * 0.55 + (0.1 if dy == 0 else 0), p,
            fontsize=12, fontweight="bold", color=col)
ax.text(0, -0.25, "Ice, action up: 0.8 up to (1,3) · 0.1 left = wall, so stay on ice · 0.1 right = hole.\nBumping into a wall or the edge = stay on the same tile and pay its reward.",
        fontsize=9, va="top")
fig.tight_layout(); fig.savefig(OUT + "fig1_map.png", dpi=150); plt.close(fig)

# 2 — V0, V1, V2 (paper part A)
V, k, delta, ok, hist = paper.value_iteration(keep_history=30)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for i, ax in enumerate(axs):
    draw_grid(ax, cfg["paper_map"], values=hist[i], title=f"V{i}" + (" (all 0)" if i == 0 else ""),
              highlight=[(1, 2), (1, 3), (2, 3)] if i == 2 else (), labels=False)
fig.suptitle("Value iteration, synchronous: each round is computed only from the round before", fontsize=12)
fig.tight_layout(); fig.savefig(OUT + "fig2_v0_v1_v2.png", dpi=150); plt.close(fig)

# 3 — convergence
start = (3, 1)
deltas = [max(abs(hist[j + 1][s] - hist[j][s]) for s in paper.states) for j in range(len(hist) - 1)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
a1.plot(range(len(hist)), [h[start] for h in hist], "o-", color="#2F6FE0")
a1.axhline(V[start], ls="--", color="#999"); a1.set_xlabel("round k"); a1.set_ylabel("V_k(start)")
a1.set_title(f"V(start) grows to {V[start]:.3f}"); a1.grid(alpha=.3)
a2.semilogy(range(1, len(deltas) + 1), deltas, "o-", color="#E8730C")
a2.axhline(1e-6, ls="--", color="#C93C3C"); a2.text(1, 1.6e-6, "stop: max change < 1e-6", color="#C93C3C", fontsize=9)
a2.set_xlabel("round k"); a2.set_ylabel("max |V_k − V_k−1|"); a2.set_title(f"Converged after {k} rounds"); a2.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT + "fig3_convergence.png", dpi=150); plt.close(fig)

# 4 — V* and policy, paper vs extended
Vp, *_ = paper.value_iteration(); Pp, _ = paper.extract_policy(Vp)
Ve, *_ = ext.value_iteration(); Pe, _ = ext.extract_policy(Ve)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
draw_grid(axs[0], cfg["paper_map"], Vp, Pp, f"Paper map: V(start) = {Vp[start]:.3f}, start goes →",
          path=[(3, 1), (3, 2), (3, 3), (2, 3), (1, 3)], highlight=[start])
draw_grid(axs[1], cfg["extended_map"], Ve, Pe, f"Extended map: V(start) = {Ve[start]:.3f}, start goes ↑",
          path=[(3, 1), (2, 1), (1, 1), (1, 2), (1, 3)], highlight=[start])
fig.text(0.5, 0.01, "Blue frame = route the policy follows. Orange = start. Only the start action changed (sand −2 on the right).",
         ha="center", fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT + "fig4_policy_paper_vs_extended.png", dpi=150); plt.close(fig)

# 5 — Part B
fl = ["SFFF", "FHFH", "FFFH", "HFFG"]
fixed = {0: "down", 1: "left", 2: "down", 3: "left", 4: "down", 6: "down", 8: "right",
         9: "down", 10: "down", 13: "right", 14: "right"}
rows = list(csv.DictReader(open("outputs/part_b_episodes.csv")))
succ = defaultdict(lambda: defaultdict(lambda: [0, 0]))
for r in rows:
    d = succ[r["condition"]][r["batch_seed"]]; d[1] += 1; d[0] += r["outcome"] == "goal"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
cmap = {"S": "#FFFFFF", "F": "#E8F3FB", "H": "#F2A3A3", "G": "#9ED9A9"}
for i in range(4):
    for j in range(4):
        n = i * 4 + j; y = 3 - i; ch = fl[i][j]
        onpath = n in (0, 4, 8, 9, 13, 14, 15)
        a1.add_patch(Rectangle((j, y), 1, 1, facecolor=cmap[ch], edgecolor="#2F6FE0" if onpath else "#333", lw=3 if onpath else 1.2))
        a1.text(j + 0.08, y + 0.88, f"{ch} {n}", fontsize=9, va="top")
        if n in fixed:
            a1.text(j + 0.5, y + 0.38, ARROW[fixed[n]], ha="center", va="center", fontsize=22, color="#2F6FE0", fontweight="bold")
a1.set_xlim(0, 4); a1.set_ylim(0, 4); a1.set_aspect("equal"); a1.axis("off")
a1.set_title("Fixed policy (written before running)\nshortest safe path 0→4→8→9→13→14→15", fontsize=11, fontweight="bold")
conds = [("not_slippery_random", "no slip\nrandom"), ("not_slippery_fixed", "no slip\nfixed"),
         ("slippery_random", "slip\nrandom"), ("slippery_fixed", "slip\nfixed")]
for x, (c, lab) in enumerate(conds):
    vals = [100 * succ[c][b][0] / succ[c][b][1] for b in ("11", "22", "33")]
    a2.bar(x, sum(vals) / 3, color=["#BBB", "#1F9D55", "#BBB", "#E8730C"][x])
    a2.scatter([x - .15, x, x + .15], vals, color="#333", zorder=3, s=18)
    a2.text(x, sum(vals) / 3 + 3, f"{sum(vals)/3:.0f}%", ha="center", fontweight="bold")
a2.set_xticks(range(4)); a2.set_xticklabels([l for _, l in conds]); a2.set_ylim(0, 112)
a2.set_ylabel("goal reached, % (dots = seeds 11/22/33)")
a2.set_title("150 episodes per condition: slipping (prob. 2/3 sideways) breaks the plan", fontsize=11)
a2.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT + "fig5_partb.png", dpi=150); plt.close(fig)

# 6 — Part C simulations
rows = list(csv.DictReader(open("outputs/part_c_episodes.csv")))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
labs, goals, holes, means = [], [], [], []
for m in ("paper", "extended"):
    for b in ("11", "22", "33"):
        rs = [r for r in rows if r["map"] == m and r["batch_seed"] == b]
        labs.append(f"{m}\n{b}"); goals.append(sum(r["outcome"] == "goal" for r in rs))
        holes.append(sum(r["outcome"] == "hole" for r in rs)); means.append(sum(float(r["discounted_return"]) for r in rs) / len(rs))
x = range(6)
a1.bar(x, goals, color="#1F9D55", label="goal"); a1.bar(x, holes, bottom=goals, color="#C93C3C", label="hole")
for i in x: a1.text(i, 51, f"{goals[i]}/50", ha="center", fontsize=9)
a1.set_xticks(list(x)); a1.set_xticklabels(labs, fontsize=9); a1.set_ylim(0, 56); a1.legend(loc="lower left")
a1.set_title("Outcomes per batch (50 episodes)")
a2.bar(x, means, color=["#2F6FE0"] * 3 + ["#9ED9A9"] * 3)
a2.axhline(Vp[start], color="#2F6FE0", ls="--", label=f"computed V(start), paper = {Vp[start]:.3f}")
a2.axhline(Ve[start], color="#1F9D55", ls=":", lw=2, label=f"computed V(start), extended = {Ve[start]:.3f}")
a2.legend(loc="upper right", fontsize=8.5); a2.set_ylim(0, 2.9)
for i in x: a2.text(i, means[i] / 2, f"{means[i]:.2f}", ha="center", fontsize=10, color="white", fontweight="bold")
a2.set_xticks(list(x)); a2.set_xticklabels(labs, fontsize=9); a2.set_title("Mean discounted return vs computed V(start)")
fig.tight_layout(); fig.savefig(OUT + "fig6_simulations.png", dpi=150); plt.close(fig)
print("figures written:", k, "rounds")
