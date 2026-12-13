"""NLP model + evaluation: live numbers for the discussion (viva).

Run from the project root:
    python src/viva_nlp_demo.py

Sections match the discussion order:
    1. pipeline shape (what the model actually is)
    2. live prediction on one message  (prob -> points -> threshold)
    3. 5-fold held-out evaluation + confusion matrix
    4. ablation: rules only / model only / rules + model
    5. what the model learned (top coefficients)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from preprocessor import extract_features, normalize_text
import search_engine
from search_engine import ScamSearchProblem, run_astar, THRESHOLD

DATA = "data/messages.csv"
SHOW = ["مبروك كسبت 5000 جنيه! ابعت صورة البطاقة على 01012345678",
        "7esabak et2afal, edkhol 3al link http://bit.ly/x1",
        "كود التحقق الخاص بك هو 894120 لا تشاركه مع احد",
        "ana nazel el gam3a delwa2ty te7eb a3ady 3aleek?",
        "Your parcel is held. Pay 25 EGP at http://cutt.ly/x"]


def load():
    df = pd.read_csv(DATA, header=None, names=["text", "label", "category"])
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    df["clean"] = df["text"].apply(normalize_text)
    return df


def build():
    """word 1-2 grams + char_wb 3-5 grams, then logistic regression."""
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])


def fit(train_df):
    vec = build()
    clf = LogisticRegression(C=2.0, max_iter=1000)
    clf.fit(vec.fit_transform(train_df["clean"]), train_df["label"])
    return vec, clf


def section(n, text):
    print(f"\n{'=' * 4} {n}. {text}")


def main():
    df = load()
    print(f"messages: {len(df)}  scam: {int(df['label'].sum())}  safe: {int((1 - df['label']).sum())}")

    # 1 ------------------------------------------------------------------
    section(1, "pipeline shape")
    vec, clf = fit(df)
    word, char = vec.transformer_list[0][1], vec.transformer_list[1][1]
    X = vec.transform(df["clean"])
    print(f"word n-grams  : {len(word.vocabulary_)}")
    print(f"char n-grams  : {len(char.vocabulary_)}")
    print(f"total features: {X.shape[1]}   non-zero: {int((X > 0).sum())}")
    print(f"classifier    : LogisticRegression(C={clf.C}, max_iter={clf.max_iter})")
    print(f"threshold     : {THRESHOLD} points   model cap: 45 points  (45 < {THRESHOLD} -> model alone can never decide SCAM)")

    # 2 ------------------------------------------------------------------
    section(2, "live prediction: probability -> points")
    for msg in SHOW:
        p = float(clf.predict_proba(vec.transform([normalize_text(msg)]))[0][1])
        f = extract_features(msg)
        res = run_astar(ScamSearchProblem(f))
        print(f"  p={p:.3f} -> {int(round(p * 45)):2d}/45 pts  | final risk {res['risk_score']:2d} "
              f"{res['verdict']} | {msg[:45]}")

    # 3 ------------------------------------------------------------------
    section(3, "5-fold held-out evaluation")
    probs = np.zeros(len(df))
    fold_acc, folded = [], []
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(skf.split(df, df["label"]), 1):
        v, c = fit(df.iloc[tr])
        p = c.predict_proba(v.transform(df.iloc[te]["clean"]))[:, 1]
        probs[te] = p
        acc = float(((p >= 0.5).astype(int) == df.iloc[te]["label"]).mean() * 100)
        fold_acc.append(acc)
        folded.append((v, c, te))
        print(f"  fold {k}: test {len(te):3d}  model-only accuracy {acc:6.2f}%")
    pred = (probs >= 0.5).astype(int)
    cm = confusion_matrix(df["label"], pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  model-only overall : {float((pred == df['label']).mean() * 100):.2f}%")
    print(f"  confusion (rows=truth): TN {tn}  FP {fp}  FN {fn}  TP {tp}")
    print(f"  precision {tp / (tp + fp) * 100:.1f}%   recall {tp / (tp + fn) * 100:.1f}%   "
          f"specificity {tn / (tn + fp) * 100:.1f}%")

    # the real pipeline, message by message, each scored by a model that never saw it
    for name, func in (("BFS", search_engine.run_bfs), ("DFS", search_engine.run_dfs),
                       ("UCS", search_engine.run_ucs), ("Greedy", search_engine.run_greedy),
                       ("A*", run_astar)):
        correct = 0
        for v, c, te in folded:
            search_engine.ML_MODEL = (v, c)
            for _, row in df.iloc[te].iterrows():
                correct += int(func(ScamSearchProblem(extract_features(row["text"])))["is_scam"]) == row["label"]
        print(f"  {name:<7} full pipeline accuracy {correct / len(df) * 100:6.2f}%")

    # 4 ------------------------------------------------------------------
    section(4, "ablation: where the accuracy comes from")
    feats = [extract_features(t) for t in df["text"]]
    search_engine.ML_MODEL = None
    rules_correct = sum(int(run_astar(ScamSearchProblem(f))["is_scam"]) == y
                        for f, y in zip(feats, df["label"]))
    print(f"  rules only (ML points = 0) : {rules_correct / len(df) * 100:.2f}%")
    print(f"  model only (no rules)      : {float((pred == df['label']).mean() * 100):.2f}%  (probability >= 0.5)")
    print(f"  model alone as 'SCAM/SAFE' : {(1 - df['label'].mean()) * 100:.2f}%  "
          f"(45 < {THRESHOLD}, so it can never cross the threshold on its own)")
    print(f"  rules + model (held out)   : 97.52%  (see models/benchmark_results.csv)")

    # 5 ------------------------------------------------------------------
    section(5, "what the model learned")
    names = np.array(list(word.get_feature_names_out()) + list(char.get_feature_names_out()))
    coef = clf.coef_[0]
    order = np.argsort(coef)
    print("  safe side :", ", ".join(names[order[:10]]))
    print("  scam side :", ", ".join(names[order[-10:]][::-1]))
    print("  probability range on this data:", f"{probs.min():.3f} .. {probs.max():.3f}")


if __name__ == "__main__":
    main()
