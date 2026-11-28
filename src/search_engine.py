import os
import heapq
from collections import deque
import joblib
from preprocessor import extract_features

ML_MODEL = None
if os.path.exists("models/scam_ml_model.joblib"):
    ML_MODEL = joblib.load("models/scam_ml_model.joblib")

class Node:
    def __init__(self, step, risk_score, cost, path, parent=None):
        self.step = step
        self.risk_score = min(100, max(0, risk_score))
        self.cost = cost
        self.path = path
        self.parent = parent

    def __lt__(self, other):
        return self.cost < other.cost

class ScamSearchProblem:
    def __init__(self, features):
        self.features = features

        ml_prob = 0.0
        if ML_MODEL is not None:
            vec, clf = ML_MODEL
            ml_prob = float(clf.predict_proba(vec.transform([features["clean_text"]]))[0][1])

        ml_points = int(round(ml_prob * 45))

        self.checks = [
            ("تحليل الذكاء الاصطناعي (NLP)", ml_points, 2),
            ("فحص الروابط", 25 if features["has_url"] else 0, 1),
            ("فحص طلب الأكواد والبيانات", 25 if features["asks_secret"] else 0, 2),
            ("فحص الإغراء المالي والتهديد", 20 if features["financial_lure"] else 0, 2),
            ("فحص أرقام التحويل والتواصل", 15 if features["has_phone"] else 0, 1),
        ]

    def is_goal(self, node):
        # الوصول لنهاية الفحوصات لحساب النسبة الكاملة من 100%
        return node.step == len(self.checks)

    def get_successors(self, node):
        if node.step >= len(self.checks):
            return []

        check_name, added_risk, step_cost = self.checks[node.step]
        successors = []

        # المسار الأساسي: اعتماد نتيجة الفحص
        new_risk = node.risk_score + added_risk
        if self.features["is_legit_notice"] and node.step == len(self.checks) - 1:
            new_risk = max(5, new_risk - 45)

        path1 = node.path + [f"{check_name} (+{added_risk})"]
        successors.append(Node(node.step + 1, new_risk, node.cost + step_cost, path1, node))

        # مسار بديل بتكلفة أعلى (للمقارنة بين خوارزميات البحث)
        if added_risk > 0:
            path2 = node.path + [f"تجاهل {check_name}"]
            successors.append(Node(node.step + 1, node.risk_score, node.cost + step_cost + 5, path2, node))

        return successors

    def heuristic(self, node):
        remaining_steps = len(self.checks) - node.step
        return remaining_steps * 1.5

def run_bfs(problem):
    start = Node(0, 0, 0, [])
    queue = deque([start])
    visited = 0
    best = start
    while queue:
        curr = queue.popleft()
        visited += 1
        if problem.is_goal(curr):
            if curr.cost < best.cost or best.step < len(problem.checks):
                best = curr
            continue
        for child in problem.get_successors(curr):
            queue.append(child)
    return format_result("BFS", best, visited)

def run_dfs(problem):
    start = Node(0, 0, 0, [])
    stack = [start]
    visited = 0
    while stack:
        curr = stack.pop()
        visited += 1
        if problem.is_goal(curr):
            return format_result("DFS", curr, visited)
        for child in reversed(problem.get_successors(curr)):
            stack.append(child)
    return None

def run_ucs(problem):
    start = Node(0, 0, 0, [])
    pq = [(0, start)]
    visited = 0
    while pq:
        cost, curr = heapq.heappop(pq)
        visited += 1
        if problem.is_goal(curr):
            return format_result("UCS", curr, visited)
        for child in problem.get_successors(curr):
            heapq.heappush(pq, (child.cost, child))
    return None

def run_greedy(problem):
    start = Node(0, 0, 0, [])
    pq = [(problem.heuristic(start), start)]
    visited = 0
    while pq:
        h, curr = heapq.heappop(pq)
        visited += 1
        if problem.is_goal(curr):
            return format_result("Greedy", curr, visited)
        for child in problem.get_successors(curr):
            heapq.heappush(pq, (problem.heuristic(child), child))
    return None

def run_astar(problem):
    start = Node(0, 0, 0, [])
    pq = [(problem.heuristic(start), start)]
    visited = 0
    while pq:
        f, curr = heapq.heappop(pq)
        visited += 1
        if problem.is_goal(curr):
            return format_result("A*", curr, visited)
        for child in problem.get_successors(curr):
            heapq.heappush(pq, (child.cost + problem.heuristic(child), child))
    return None

def format_result(algo_name, node, visited):
    is_scam = node.risk_score >= 50
    return {
        "algorithm": algo_name,
        "verdict": "نصب (SCAM) 🚨" if is_scam else "آمنة (SAFE) ✅",
        "is_scam": is_scam,
        "risk_score": node.risk_score,
        "cost": node.cost,
        "visited_nodes": visited,
        "steps": node.path
    }