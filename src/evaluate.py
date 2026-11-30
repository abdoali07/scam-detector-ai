import os
import time 
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.model_selection import cross_val_score
import joblib

from preprocessor import extract_features, normalize_text
from search_engine import ScamSearchProblem, run_bfs, run_dfs, run_ucs, run_greedy, run_astar
os.makedirs ("models" , exist_ok = true )


df = pd.read_csv("data/messages.csv", header=None, names=["text", "label", "category"])
df = df.dropna(subset=["text", "label"]) .copy()
df["label"] = df["label"].astype(int) 
if not set (df ["label"] . unique ()).issubset ({0,1}) :
    raise valueError(...)
df["clean"] = df["text"].apply(normalize_text)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

test_df = df.loc[X_test.index].copy()


# دمج تحليل الكلمات مع تحليل مقاطع الحروف (ممتاز للعربي والفرانكو)
vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
])

pipeline = Pipeline([
    ("features", vectorizer),
    ("classifier", LogisticRegression(
        C=2.0,
        max_iter=1000,
        random_state=42
    ))
])

cv_scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)
print(f"5-Fold CV Accuracy: {cv_scores.mean() * 100:.2f}%")
pipeline.fit(X_train, y_train)

trained_vectorizer = pipeline.named_steps["features"]
trained_classifier = pipeline.named_steps["classifier"]

import search_engine

search_engine.ML_MODEL = (
    trained_vectorizer,
    trained_classifier
)

ml_prob = float(
    clf.predict_proba(
        vec.transform([features["clean_text"]])
    )[0][1]
)


algos = {"BFS": run_bfs, "DFS": run_dfs, "UCS": run_ucs, "Greedy": run_greedy, "A*": run_astar}
summary = []

for name, func in algos.items():
    correct, total_nodes, total_cost = 0, 0, 0
    start_time = time.perf_counter()
    
    for _, row in df.iterrows():
        
        features = extract_features(row["text"])
problem = ScamSearchProblem(features)
result = func(problem)

actual_label = int(row["label"])
predicted_label = int(result["is_scam"])
if predicted_label == actual_label:
    correct += 1

    elapsed = (time.perf_counter() - start_time) * 1000
    n = len(test_df)
    summary.append({
        "Algorithm": name,
        "Accuracy (%)": round((correct / n) * 100, 2),
        "Avg Visited Nodes": round(total_nodes / n, 2),
        "Avg Path Cost": round(total_cost / n, 2),
        "Time (ms)": round(elapsed, 2)
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv("models/benchmark_results.csv", index=False)
print(f"Total Dataset: {len(df)} messages")
print(f"Testing Dataset: {len(test_df)} messages")
print(summary_df.to_string(index=False))

plt.figure(figsize=(9, 5))
bars = plt.bar(summary_df["Algorithm"], summary_df["Avg Visited Nodes"], color=["#4A90E2", "#50E3C2", "#F5A623", "#BD10E0", "#D0021B"])
plt.title("Average Visited Nodes per Search Algorithm (Lower = More Efficient)")
plt.ylabel("Avg Visited Nodes")
for b in bars:
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2, f"{b.get_height()}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("models/algorithm_comparison.png", dpi=150)
