import os
import sys
import sqlite3
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from flask import Flask, jsonify, request, send_from_directory
from preprocessor import extract_features
from search_engine import ScamSearchProblem, run_bfs, run_dfs, run_ucs, run_greedy, run_astar

app = Flask(__name__)
DB = "data/scans.db"
REASONS = {
    "has_url": "Contains a link",
    "asks_secret": "Asks for sensitive data (card, OTP, password)",
    "financial_lure": "Prize, threat, payment request or pressure",
    "has_phone": "Contains a mobile number",
    "is_legit_notice": "Looks like an official notification",
}


def query(sql, args=()):
    con = sqlite3.connect(DB)
    try:
        with con:
            return con.execute(sql, args).fetchall()
    finally:
        con.close()


query("""CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message TEXT NOT NULL,
    is_scam INTEGER NOT NULL,
    risk INTEGER NOT NULL,
    created_at TEXT DEFAULT (datetime('now', 'localtime'))
)""")


@app.get("/")
def home():
    return send_from_directory("web", "index.html")


@app.post("/api/check")
def check():
    message = str((request.get_json(silent=True) or {}).get("message", "")).strip()
    if not message or len(message) > 5000:
        return jsonify(error="Enter a message (up to 5000 characters)."), 400
    features = extract_features(message)
    problem = ScamSearchProblem(features)
    results = [f(problem) for f in (run_bfs, run_dfs, run_ucs, run_greedy, run_astar)]
    result = results[-1]  # القرار النهائي من A*
    query("INSERT INTO scans (message, is_scam, risk) VALUES (?, ?, ?)",
          (message, int(result["is_scam"]), result["risk_score"]))
    return jsonify(is_scam=result["is_scam"], risk=result["risk_score"],
                   algorithms=[{"name": r["algorithm"], "cost": r["cost"], "nodes": r["visited_nodes"],
                                "path": " → ".join(r["steps"])}
                               for r in results],
                   reasons=[text for key, text in REASONS.items() if features[key]])


@app.get("/api/history")
def history():
    rows = query("SELECT message, is_scam, risk, created_at FROM scans ORDER BY id DESC LIMIT 10")
    return jsonify([dict(zip(("message", "is_scam", "risk", "time"), row)) for row in rows])


if __name__ == "__main__":
    app.run(port=5000)