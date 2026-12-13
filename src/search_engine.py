import os
import heapq
from collections import deque
from itertools import combinations
import joblib

ML_MODEL = None
if os.path.exists("models/scam_ml_model.joblib"):
    ML_MODEL = joblib.load("models/scam_ml_model.joblib")

THRESHOLD = 50


class Node:  # STATE = الفحوصات اللي اتعملت + درجة الخطورة
    def __init__(self, done, risk, cost, path):
        self.done, self.risk, self.cost, self.path = done, risk, cost, path


class ScamSearchProblem:
    def __init__(self, features):
        ml_prob = 0.0
        if ML_MODEL is not None:
            vec, clf = ML_MODEL
            ml_prob = float(clf.predict_proba(vec.transform([features["clean_text"]]))[0][1])
        # (اسم الفحص, النقاط الفعلية, أقصى نقاط, التكلفة)
        self.checks = [
            ("NLP model", int(round(ml_prob * 45)), 45, 3),
            ("Link check", 25 if features["has_url"] else 0, 25, 1),
            ("Secret data check", 35 if features["asks_secret"] else 0, 35, 2),
            ("Lure/threat check", 30 if features["financial_lure"] else 0, 30, 2),
            ("Phone check", 15 if features["has_phone"] else 0, 15, 1),
        ]
        self.start_risk = -45 if features["is_legit_notice"] else 0

    def initial_state(self):  # INITIAL STATE
        return Node(frozenset(), self.start_risk, 0, [])

    def remaining(self, node):
        return [i for i in range(len(self.checks)) if i not in node.done]

    def actions(self, node):  # ACTIONS: نختار أي فحص لسه متعملش
        return self.remaining(node)

    def result(self, node, i):  # TRANSITION MODEL + PATH COST
        name, points, _, cost = self.checks[i]
        return Node(node.done | {i}, node.risk + points, node.cost + cost,
                    node.path + [f"{name} (+{points})"])

    def is_goal(self, node):  # GOAL TEST: القرار بقى مؤكد
        possible = sum(self.checks[i][2] for i in self.remaining(node))
        return node.risk >= THRESHOLD or node.risk + possible < THRESHOLD

    def heuristic(self, node):
        """أقل تكلفة ممكن توصلنا لقرار (عمرها ما تبالغ = admissible)"""
        if self.is_goal(node):
            return 0
        left = self.remaining(node)
        need_scam = THRESHOLD - node.risk
        need_safe = node.risk + sum(self.checks[i][2] for i in left) - THRESHOLD + 1
        need = min(need_scam, need_safe)
        return min(sum(self.checks[i][3] for i in group)
                   for size in range(1, len(left) + 1)
                   for group in combinations(left, size)
                   if sum(self.checks[i][2] for i in group) >= need)


def search(problem, name, priority=None, lifo=False):
    start = problem.initial_state()
    frontier = deque([start]) if priority is None else [(priority(start), 0, start)]
    explored, visited, counter = set(), 0, 0
    while frontier:
        if priority is None:
            node = frontier.pop() if lifo else frontier.popleft()
        else:
            node = heapq.heappop(frontier)[2]
        if node.done in explored:
            continue
        explored.add(node.done)
        visited += 1
        if problem.is_goal(node):
            return format_result(name, problem, node, visited)
        actions = problem.actions(node)
        for action in (reversed(actions) if lifo else actions):
            child = problem.result(node, action)
            if priority is None:
                frontier.append(child)
            else:
                counter += 1
                heapq.heappush(frontier, (priority(child), counter, child))


def run_bfs(p):
    return search(p, "BFS")


def run_dfs(p):
    return search(p, "DFS", lifo=True)


def run_ucs(p):
    return search(p, "UCS", lambda n: n.cost)


def run_greedy(p):
    return search(p, "Greedy", p.heuristic)


def run_astar(p):
    return search(p, "A*", lambda n: n.cost + p.heuristic(n))


def format_result(name, problem, node, visited):
    is_scam = node.risk >= THRESHOLD
    # النسبة المعروضة من كل الأدلة، وعمرها ما توصل 100
    full = max(5, problem.start_risk + sum(c[1] for c in problem.checks))
    shown = full if full <= 50 else round(50 + (full - 50) * 0.47)
    return {
        "algorithm": name,
        "verdict": "نصب (SCAM) 🚨" if is_scam else "آمنة (SAFE) ✅",
        "is_scam": is_scam,
        "risk_score": shown,
        "cost": node.cost,
        "visited_nodes": visited,
        "steps": node.path,
    }