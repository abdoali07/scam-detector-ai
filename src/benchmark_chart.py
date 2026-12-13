"""Figure 4: Path cost vs visited nodes for the five search algorithms (all 161 messages).

Run from the project root:  python src/benchmark_chart.py
Reads models/benchmark_results.csv (created by python src/evaluate.py).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAVY, GRAY = "#0f172a", "#475569"
COLORS = {"BFS": "#4A90E2", "DFS": "#50E3C2", "UCS": "#F5A623", "Greedy": "#BD10E0", "A*": "#D0021B"}

df = pd.read_csv("models/benchmark_results.csv")
algos = list(df["Algorithm"])
cost = list(df["Avg Path Cost"])
nodes = list(df["Avg Visited Nodes"])
best_cost = min(cost)
optimal = [c == best_cost for c in cost]
cols = [COLORS[a] for a in algos]

fig = plt.figure(figsize=(18, 9.5))
gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.15], hspace=0.38, wspace=0.22)


def bars(ax, values, title, ylabel, mark=None):
    b = ax.bar(algos, values, color=cols, edgecolor=[NAVY if m else "none" for m in (mark or [False] * len(algos))],
               linewidth=3)
    ax.set_title(title, fontsize=14, fontweight="bold", color=NAVY, pad=12)
    ax.set_ylabel(ylabel, color=GRAY)
    ax.set_ylim(0, max(values) * 1.28)
    ax.spines[["top", "right"]].set_visible(False)
    for rect, v in zip(b, values):
        ax.text(rect.get_x() + rect.get_width() / 2, v + max(values) * 0.02, f"{v}", ha="center",
                fontweight="bold", fontsize=11, color=NAVY)
    return b


# 1) path cost
ax1 = fig.add_subplot(gs[0, 0])
b = bars(ax1, cost, "Avg Path Cost  (lower = cheaper checks)", "cost of the checks that were run", optimal)
ax1.axhline(best_cost, color=NAVY, ls="--", lw=1.2)
for rect, opt in zip(b, optimal):
    if opt:
        ax1.text(rect.get_x() + rect.get_width() / 2, best_cost / 2, "OPTIMAL", ha="center", va="center",
                 rotation=90, color="white", fontweight="bold", fontsize=11)

# 2) visited nodes
ax2 = fig.add_subplot(gs[0, 1])
bars(ax2, nodes, "Avg Visited Nodes  (lower = faster search)", "nodes expanded per message")
ucs, astar = nodes[algos.index("UCS")], nodes[algos.index("A*")]
ax2.text(0.5, 0.97, f"A* visits {round((ucs - astar) / ucs * 100)}% fewer nodes than UCS\n(same optimal cost)",
         transform=ax2.transAxes, ha="center", va="top", fontsize=10.5, color=COLORS["A*"], fontweight="bold")

# 3) trade-off scatter
ax3 = fig.add_subplot(gs[0, 2])
pts = sorted(zip(nodes, cost, algos))
front = [p for p in pts if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in pts)]
ax3.plot([p[0] for p in front], [p[1] for p in front], "--", color=GRAY, lw=1.4, zorder=1)
for n, c, a in pts:
    ax3.scatter(n, c, s=330, color=COLORS[a], edgecolor=NAVY if c == best_cost else "white", linewidth=2.4, zorder=3)
    ax3.annotate(a, (n, c), textcoords="offset points", xytext=(0, 17), ha="center", fontweight="bold", color=NAVY)
ax3.set_xlabel("avg visited nodes", color=GRAY)
ax3.set_ylabel("avg path cost", color=GRAY)
ax3.set_title("Trade-off  (bottom-left = better)", fontsize=14, fontweight="bold", color=NAVY, pad=12)
ax3.set_xlim(min(nodes) - 2, max(nodes) + 3)
ax3.set_ylim(min(cost) - 0.5, max(cost) + 0.6)
ax3.spines[["top", "right"]].set_visible(False)
ax3.grid(alpha=0.25)
ax3.text(0.98, 0.04, "dashed line = best trade-offs among these five", transform=ax3.transAxes, ha="right",
         fontsize=9, color=GRAY, style="italic")

# 4) table
ax4 = fig.add_subplot(gs[1, :])
ax4.axis("off")
cell = df.copy()
cell["Time (ms)"] = cell["Time (ms)"].round(0).astype(int)
table = ax4.table(cellText=cell.values, colLabels=list(cell.columns), loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(11.5)
table.scale(1, 1.75)
for (r, c), t in table.get_celld().items():
    t.set_edgecolor("#e2e8f0")
    if r == 0:
        t.set_facecolor(NAVY)
        t.set_text_props(color="white", fontweight="bold")
    elif cell.iloc[r - 1]["Algorithm"] == "A*":
        t.set_facecolor("#fee2e2")
        t.set_text_props(fontweight="bold")

fig.suptitle("Five search algorithms, same accuracy, different efficiency", fontsize=20, fontweight="bold",
             color=NAVY, y=0.985)
fig.text(0.5, 0.925, "Averages over all 161 messages (5-fold cross-validation).  All five reach the same decision, "
         "so only the cost of reaching it differs.", ha="center", fontsize=11.5, color=GRAY)

os.makedirs("figures", exist_ok=True)
out = "figures/04_path_cost_and_nodes.png"
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("saved", out)