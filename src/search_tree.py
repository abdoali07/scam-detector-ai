"""Figure 3: Search trees for the same message solved by BFS, DFS and A*.

Run from the project root:  python src/search_tree.py
The search is re-run step by step with exactly the same logic as search_engine.py
(same explored set, same frontier order) and the result is checked against the real
run_bfs / run_dfs / run_astar before drawing, so the figure shows what the app does.

Each box = a node the search VISITED (expanded).  Number in the circle = visit order.
g = path cost so far, h = heuristic (cheapest cost still needed to reach a decision).
Gray chips = nodes that were generated but never visited.
"""
import heapq
import os
import sys
import warnings
from collections import deque

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

from diagrams import ENTRIES
from preprocessor import extract_features
from search_engine import ScamSearchProblem, run_bfs, run_dfs, run_ucs, run_greedy, run_astar

CODES = ["N", "L", "S", "T", "P"]
NAVY, BLUE, RED, GREEN, GRAY = "#0f172a", "#1d4ed8", "#b91c1c", "#15803d", "#475569"
REAL = {"BFS": run_bfs, "DFS": run_dfs, "UCS": run_ucs, "Greedy": run_greedy, "A*": run_astar}


def trace(problem, kind):
    """Same algorithm as search_engine.search(), but records every generated node."""
    start = problem.initial_state()
    prio = {"BFS": None, "DFS": None, "UCS": lambda n: n.cost, "Greedy": problem.heuristic,
            "A*": lambda n: n.cost + problem.heuristic(n)}[kind]
    lifo = kind == "DFS"
    recs = []

    def new(node, parent, action):
        r = dict(i=len(recs), done=tuple(sorted(node.done)), risk=node.risk, g=node.cost,
                 h=problem.heuristic(node), parent=parent, action=action, order=None,
                 status="frontier", kids=[])
        recs.append(r)
        if parent is not None:
            recs[parent]["kids"].append(r["i"])
        return r

    root = new(start, None, None)
    frontier = deque([(start, root)]) if prio is None else [(prio(start), 0, (start, root))]
    explored, visited, counter, goal = set(), 0, 0, None
    while frontier:
        if prio is None:
            node, rec = frontier.pop() if lifo else frontier.popleft()
        else:
            node, rec = heapq.heappop(frontier)[2]
        if node.done in explored:
            rec["status"] = "skipped"
            continue
        explored.add(node.done)
        visited += 1
        rec["order"] = visited
        if problem.is_goal(node):
            rec["status"] = "goal"
            goal = rec
            break
        rec["status"] = "expanded"
        actions = problem.actions(node)
        for a in (reversed(actions) if lifo else actions):
            child = problem.result(node, a)
            crec = new(child, rec["i"], a)
            if prio is None:
                frontier.append((child, crec))
            else:
                counter += 1
                heapq.heappush(frontier, (prio(child), counter, (child, crec)))
    return recs, goal, visited


def path_to(recs, i):
    out = []
    while i is not None:
        out.append(i)
        i = recs[i]["parent"]
    return out


def layout(recs):
    """Tidy tree: leaves get consecutive x, parents are centered over their children."""
    pos, nxt = {}, [0.0]

    def go(i, depth):
        kids = sorted(recs[i]["kids"], key=lambda k: recs[k]["action"])
        if not kids:
            pos[i] = (nxt[0], depth)
            nxt[0] += 1.0
        else:
            for k in kids:
                go(k, depth + 1)
            pos[i] = ((pos[kids[0]][0] + pos[kids[-1]][0]) / 2, depth)

    go(0, 0)
    return pos


def draw(ax, recs, goal, visited, kind, scam):
    pos = layout(recs)
    sol = set()
    cur = goal["i"]
    while cur is not None:
        sol.add(cur)
        cur = recs[cur]["parent"]
    maxd = max(d for _, d in pos.values())
    xs = [x for x, _ in pos.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(-0.9, maxd + 0.9)
    ax.invert_yaxis()
    ax.axis("off")
    S = 1.0  # horizontal spacing is 1 per leaf

    # edges
    for r in recs:
        if r["parent"] is None:
            continue
        (x1, y1), (x2, y2) = pos[r["parent"]], pos[r["i"]]
        on = r["i"] in sol
        ax.plot([x1, x2], [y1 + 0.2, y2 - 0.2], color=(RED if scam else GREEN) if on else "#cbd5e1",
                lw=3.2 if on else 1.0, zorder=1, solid_capstyle="round")
        ax.text((x1 + x2) / 2 + 0.07, (y1 + y2) / 2, "+" + CODES[r["action"]], fontsize=8,
                color=BLUE if r["order"] else "#94a3b8", fontweight="bold", va="center", zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.4))

    # nodes
    for r in recs:
        x, y = pos[r["i"]]
        name = "{" + ",".join(CODES[i] for i in r["done"]) + "}" if r["done"] else "{ }"
        if r["order"] is None:
            ax.add_patch(FancyBboxPatch((x - 0.42, y - 0.12), 0.84, 0.24, boxstyle="round,pad=0,rounding_size=0.05",
                                        ec="#94a3b8", fc="#f1f5f9", lw=1, zorder=2))
            ax.text(x, y, name, ha="center", va="center", fontsize=7.2, color="#64748b",
                    family="DejaVu Sans Mono", zorder=3)
            continue
        is_goal = r["status"] == "goal"
        edge = (RED if scam else GREEN) if is_goal else BLUE
        face = ("#fee2e2" if scam else "#dcfce7") if is_goal else "#dbeafe"
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.28), 1.1, 0.56, boxstyle="round,pad=0,rounding_size=0.08",
                                    ec=edge, fc=face, lw=2.6 if r["i"] in sol else 1.8, zorder=2))
        ax.text(x, y - 0.12, name, ha="center", va="center", fontsize=9, fontweight="bold",
                family="DejaVu Sans Mono", color=NAVY, zorder=3)
        label = f"g={r['g']} h={r['h']}"
        ax.text(x, y + 0.05, label, ha="center", va="center", fontsize=7.8, color=GRAY, zorder=3)
        if kind in ("A*", "UCS", "Greedy"):
            f = {"A*": r["g"] + r["h"], "UCS": r["g"], "Greedy": r["h"]}[kind]
            sym = {"A*": "f=g+h", "UCS": "f=g", "Greedy": "f=h"}[kind]
            ax.text(x, y + 0.2, f"{sym}={f}", ha="center", va="center", fontsize=7.8, color=BLUE,
                    fontweight="bold", zorder=3)
        ax.plot([x - 0.55], [y - 0.28], "o", ms=17, mfc=NAVY, mec="white", mew=1.5, zorder=5)
        ax.text(x - 0.55, y - 0.28, str(r["order"]), ha="center", va="center", fontsize=8.5,
                color="white", fontweight="bold", zorder=6)

    ax.set_title(f"{kind}:  visited {visited} nodes,  solution cost {goal['g']}"
                 + ("  (optimal)" if kind in ("A*", "UCS") else ""),
                 fontsize=16, fontweight="bold", color=NAVY, loc="center", pad=10)


def main(msg=ENTRIES[0][1]):
    problem = ScamSearchProblem(extract_features(msg))
    os.makedirs("figures", exist_ok=True)
    out_dir = "figures"
    results = {}
    for kind in ("BFS", "DFS", "A*"):
        recs, goal, visited = trace(problem, kind)
        real = REAL[kind](problem)
        assert (visited, goal["g"]) == (real["visited_nodes"], real["cost"]), (kind, visited, real)
        results[kind] = (recs, goal, visited)
        width = max(9, 0.62 * sum(1 for r in recs if not r["kids"]) + 3)
        depth = max(len(path_to(recs, r["i"])) for r in recs)
        fig, ax = plt.subplots(figsize=(width, 1.9 + 1.25 * depth))
        draw(ax, recs, goal, visited, kind, real["is_scam"])
        legend = ("Circle = visit order     g = path cost so far     h = cheapest cost still needed to decide"
                  "     gray chip = generated, never visited")
        fig.text(0.5, -0.01, legend, ha="center", fontsize=9.5, color=GRAY)
        path = f"{out_dir}/03_search_tree_{kind.replace('*', 'star').lower()}.png"
        fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        steps = " -> ".join(real["steps"])
        print(f"saved {path} | visited={visited} cost={goal['g']} | {steps}")


if __name__ == "__main__":
    main()