import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.model_selection import cross_val_score
import joblib

from preprocessor import extract_features, normalize_text
from search_engine import ScamSearchProblem, run_bfs, run_dfs, run_ucs, run_greedy, run_astar

df = pd.read_csv("data/messages.csv", header=None, names=["text", "label", "category"])
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)
df["clean"] = df["text"].apply(normalize_text)

# دمج تحليل الكلمات مع تحليل مقاطع الحروف (ممتاز للعربي والفرانكو)
vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
])

X = vectorizer.fit_transform(df["clean"])
clf = LogisticRegression(C=2.0, max_iter=1000)
cv_acc = cross_val_score(clf, X, df["label"], cv=5).mean() * 100

clf.fit(X, df["label"])
joblib.dump((vectorizer, clf), "models/scam_ml_model.joblib")
print(f"✅ دقة موديل الـ NLP (5-Fold CV): {cv_acc:.2f}%\n")

# إعادة تحميل الموديل داخل search_engine وتشغيل التقييم
import search_engine
search_engine.ML_MODEL = (vectorizer, clf)

algos = {"BFS": run_bfs, "DFS": run_dfs, "UCS": run_ucs, "Greedy": run_greedy, "A*": run_astar}
summary = []

for name, func in algos.items():
    correct, total_nodes, total_cost = 0, 0, 0
    t0 = time.perf_counter()
    for _, row in df.iterrows():
        prob = ScamSearchProblem(extract_features(row["text"]))
        res = func(prob)
        if int(res["is_scam"]) == row["label"]:
            correct += 1
        total_nodes += res["visited_nodes"]
        total_cost += res["cost"]
    elapsed = (time.perf_counter() - t0) * 1000
    n = len(df)
    summary.append({
        "Algorithm": name,
        "Accuracy (%)": round((correct / n) * 100, 2),
        "Avg Visited Nodes": round(total_nodes / n, 2),
        "Avg Path Cost": round(total_cost / n, 2),
        "Time (ms)": round(elapsed, 2)
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv("models/benchmark_results.csv", index=False)
print("📊 نتائج التقييم الشامل على الـ 161 رسالة:")
print(summary_df.to_string(index=False))

plt.figure(figsize=(7, 4))
bars = plt.bar(summary_df["Algorithm"], summary_df["Avg Visited Nodes"], color=["#4A90E2", "#50E3C2", "#F5A623", "#BD10E0", "#D0021B"])
plt.title("Average Visited Nodes per Search Algorithm (Lower = More Efficient)")
plt.ylabel("Avg Visited Nodes")
for b in bars:
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2, f"{b.get_height()}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("models/algorithm_comparison.png", dpi=150)