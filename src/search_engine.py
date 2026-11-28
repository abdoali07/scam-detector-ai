import heapq
from collections import deque
from preprocessor import extract_features

class Node:
    def __init__(self, step, risk_score, cost, path, parent=None):
        self.step = step              # خطوة الفحص الحالية (من 0 لـ 4)
        self.risk_score = risk_score  # مجموع نقط الخطر اللي اتجمعت
        self.cost = cost              # التكلفة g(n)
        self.path = path              # خطوات القرار اللي الـ Agent خدها
        self.parent = parent

    def __lt__(self, other):
        return self.cost < other.cost

class ScamSearchProblem:
    def __init__(self, features):
        self.features = features
        self.checks = [
            ("فحص الروابط", 35 if features["has_url"] else 0, 2),
            ("فحص الروابط المختصرة", 25 if features["is_short_url"] else 0, 1),
            ("فحص أرقام الموبايل", 20 if features["has_phone"] else 0, 2),
            ("فحص كلمات النصب", features["keyword_score"], 3),
        ]

    def is_goal(self, node):
        if self.features["is_official_bank"] and node.step == len(self.checks):
            return True
        return node.risk_score >= 60 or node.step == len(self.checks)

    def get_successors(self, node):
        if node.step >= len(self.checks):
            return []
        
        check_name, added_risk, step_cost = self.checks[node.step]
        successors = []

        # المسار 1: اعتماد نتيجة الفحص وإضافة نقط الخطر
        new_risk = node.risk_score + added_risk
        if self.features["is_official_bank"]:
            new_risk = max(0, new_risk - 30)
            
        path1 = node.path + [f"{check_name} (+{added_risk})"]
        successors.append(Node(node.step + 1, new_risk, node.cost + step_cost, path1, node))

        # المسار 2: تخطي الفحص ده
        path2 = node.path + [f"تخطي {check_name} (+0)"]
        successors.append(Node(node.step + 1, node.risk_score, node.cost + step_cost + 2, path2, node))

        return successors

    def heuristic(self, node):
        remaining_risk = max(0, 60 - node.risk_score)
        return remaining_risk / 10.0

# --- الخوارزميات الخمسة ---

def run_bfs(problem):
    start = Node(0, 0, 0, [])
    queue = deque([start])
    visited_nodes = 0

    while queue:
        current = queue.popleft()
        visited_nodes += 1
        if problem.is_goal(current):
            return format_result("BFS", current, visited_nodes)
        for child in problem.get_successors(current):
            queue.append(child)
    return None

def run_dfs(problem):
    start = Node(0, 0, 0, [])
    stack = [start]
    visited_nodes = 0

    while stack:
        current = stack.pop()
        visited_nodes += 1
        if problem.is_goal(current):
            return format_result("DFS", current, visited_nodes)
        for child in reversed(problem.get_successors(current)):
            stack.append(child)
    return None

def run_ucs(problem):
    start = Node(0, 0, 0, [])
    pq = [(0, start)]
    visited_nodes = 0

    while pq:
        cost, current = heapq.heappop(pq)
        visited_nodes += 1
        if problem.is_goal(current):
            return format_result("UCS", current, visited_nodes)
        for child in problem.get_successors(current):
            heapq.heappush(pq, (child.cost, child))
    return None

def run_greedy(problem):
    start = Node(0, 0, 0, [])
    pq = [(problem.heuristic(start), start)]
    visited_nodes = 0

    while pq:
        h, current = heapq.heappop(pq)
        visited_nodes += 1
        if problem.is_goal(current):
            return format_result("Greedy", current, visited_nodes)
        for child in problem.get_successors(current):
            heapq.heappush(pq, (problem.heuristic(child), child))
    return None

def run_astar(problem):
    start = Node(0, 0, 0, [])
    pq = [(0 + problem.heuristic(start), start)]
    visited_nodes = 0

    while pq:
        f, current = heapq.heappop(pq)
        visited_nodes += 1
        if problem.is_goal(current):
            return format_result("A*", current, visited_nodes)
        for child in problem.get_successors(current):
            f_score = child.cost + problem.heuristic(child)
            heapq.heappush(pq, (f_score, child))
    return None

def format_result(algo_name, node, visited):
    is_scam = node.risk_score >= 60
    return {
        "algorithm": algo_name,
        "verdict": "نصب (SCAM) 🚨" if is_scam else "آمنة (SAFE) ✅",
        "risk_score": node.risk_score,
        "cost": node.cost,
        "visited_nodes": visited,
        "steps": node.path
    }

# تجربة سريعة لكل الخوارزميات على رسالة واحدة
if __name__ == "__main__":
    msg = "مبرووووك كسبت ايفون 15 اضغط هنا http://bit.ly/win او كلم 01012345678"
    features = extract_features(msg)
    problem = ScamSearchProblem(features)

    for algo in [run_bfs, run_dfs, run_ucs, run_greedy, run_astar]:
        res = algo(problem)
        print(f"{res['algorithm']:6} | النتيجة: {res['verdict']} | الخطر: {res['risk_score']} | Nodes اتفحصت: {res['visited_nodes']}")