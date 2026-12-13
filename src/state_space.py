"""Figure 2: the full State Space Graph (all 2^5 = 32 states) of the scam-detection agent.

Run from the project root:  python src/state_space.py
Every number is computed by the real project code (search_engine.py).
Colors: red = SCAM goal, green = SAFE goal, gray = undecided.
Dashed = goal states the search never reaches (it stops at the first goal on a path).
Blue arrows = the optimal path found by A*.
"""
import os
import sys
import warnings
from itertools import combinations

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from diagrams import analyse, ENTRIES, SAFE_MSG
from search_engine import Node, THRESHOLD

CODES = ["N", "L", "S", "T", "P"]
NAVY, BLUE, RED, GREEN, GRAY = "#0f172a", "#1d4ed8", "#b91c1c", "#15803d", "#475569"
W, H = 0.98, 0.66


def build(msg):
    feats, prob, res, *_ = analyse(msg)
    n = len(prob.checks)
    states = {}
    for size in range(n + 1):
        for combo in combinations(range(n), size):
            risk = prob.start_risk + sum(prob.checks[i][1] for i in combo)
            cost = sum(prob.checks[i][3] for i in combo)
            node = Node(frozenset(combo), risk, cost, [])
            goal = prob.is_goal(node)
            states[combo] = dict(risk=risk, cost=cost, goal=goal, scam=risk >= THRESHOLD)
    # a goal state is only reached by search if no strict subset of it is already a goal
    for combo, st in states.items():
        st["reached"] = st["goal"] and not any(
            states[sub]["goal"] for size in range(len(combo))
            for sub in combinations(combo, size))
    path, cur = [()], []
    names = [c[0] for c in prob.checks]
    for step in res["steps"]:
        cur.append(names.index(step.rsplit(" (+", 1)[0]))
        path.append(tuple(sorted(cur)))
    return prob, states, path


def draw(msg, label, out):
    prob, states, path = build(msg)
    n = len(prob.checks)
    pos = {}
    for size in range(n + 1):
        row = [c for c in states if len(c) == size]
        xs = [5.5] if len(row) == 1 else [0.8 + k * (9.4 / (len(row) - 1)) for k in range(len(row))]
        for c, x in zip(row, xs):
            pos[c] = (x, 6.0 - size * 1.15)

    fig, ax = plt.subplots(figsize=(17, 10))
    ax.set_xlim(-1.3, 11.2)
    ax.set_ylim(-1.7, 7.2)
    ax.axis("off")

    # edges
    path_edges = set(zip(path, path[1:]))
    for c in states:
        for i in range(n):
            if i in c:
                continue
            child = tuple(sorted(c + (i,)))
            (x1, y1), (x2, y2) = pos[c], pos[child]
            on_path = (c, child) in path_edges
            faded = states[c]["goal"]
            ax.add_patch(FancyArrowPatch(
                (x1, y1 - H / 2), (x2, y2 + H / 2), arrowstyle="-|>", mutation_scale=9 if not on_path else 20,
                lw=3.4 if on_path else 0.8, color=BLUE if on_path else ("#cbd5e1" if faded else "#94a3b8"),
                ls="--" if faded and not on_path else "-", alpha=1 if on_path else 0.75,
                zorder=5 if on_path else 1))

    # nodes
    for c, st in states.items():
        x, y = pos[c]
        if st["goal"]:
            edge, face = (RED, "#fee2e2") if st["scam"] else (GREEN, "#dcfce7")
        else:
            edge, face = GRAY, "white"
        on_path = c in path
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.12",
                                    ec=BLUE if on_path else edge, fc=face, zorder=3,
                                    lw=3.0 if on_path else (2.2 if st["reached"] else 1.2),
                                    ls="-" if (st["reached"] or not st["goal"]) else "--"))
        name = "{" + ",".join(CODES[i] for i in c) + "}" if c else "{ }"
        ax.text(x, y + 0.11, name, ha="center", va="center", fontsize=10, fontweight="bold",
                family="DejaVu Sans Mono", color=NAVY, zorder=4)
        ax.text(x, y - 0.15, f"risk {st['risk']}", ha="center", va="center", fontsize=8.5, color=GRAY, zorder=4)

    for size in range(n + 1):
        ax.text(-1.25, 6.0 - size * 1.15, f"{size} check{'s' if size != 1 else ''}\ndone", ha="left", va="center", fontsize=9.5,
                color=GRAY, style="italic")

    total = len(states)
    reached = sum(1 for s in states.values() if not s["goal"] or s["reached"])
    pruned = total - reached
    best_cost = states[path[-1]]["cost"]
    ax.text(5.5, 7.15, f"State Space Graph: {label}", ha="center", va="top", fontsize=19,
            fontweight="bold", color=NAVY)
    ax.text(5.5, 6.75, f"{total} states.  The search can reach only {reached}; the other {pruned} are below a goal "
            f"(dashed) and never expanded.  A* path cost = {best_cost}.", ha="center", va="top",
            fontsize=11.5, color=GRAY)

    legend = "   ".join(f"{CODES[i]} = {prob.checks[i][0]} (cost {prob.checks[i][3]}, max +{prob.checks[i][2]})"
                        for i in range(n))
    ax.text(5.5, -0.35, legend, ha="center", fontsize=10, color=NAVY, family="DejaVu Sans")
    items = [(RED, "#fee2e2", "SCAM goal  (risk >= 50)"), (GREEN, "#dcfce7", "SAFE goal  (cannot reach 50)"),
             (GRAY, "white", "undecided"), (BLUE, "white", "A* optimal path")]
    for k, (e, f, t) in enumerate(items):
        lx = 0.9 + k * 2.75
        ax.add_patch(FancyBboxPatch((lx, -1.15), 0.42, 0.28, boxstyle="round,pad=0,rounding_size=0.06",
                                    ec=e, fc=f, lw=2.4))
        ax.text(lx + 0.55, -1.01, t, va="center", fontsize=10, color=NAVY)
    ax.text(5.5, -1.55, "Initial state = top node.  Each arrow = one action (run one more check).",
            ha="center", fontsize=10.5, color=GRAY, style="italic")

    os.makedirs("figures", exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print("saved", out, "| reachable", reached, "pruned", pruned, "A* path", [list(p) for p in path], "cost", best_cost)


if __name__ == "__main__":
    draw(ENTRIES[0][1], "scam message example", "figures/02_state_space_scam.png")
    draw(SAFE_MSG, "official notice (safe) example", "figures/02_state_space_safe.png")