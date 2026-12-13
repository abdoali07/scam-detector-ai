# AI Scam Detector

Detects scam messages written in Egyptian Arabic, Franco-Arabic and English.

## How it works
1. `src/preprocessor.py`: normalizes text and extracts features with regex rules.
2. TF-IDF (word and character n-grams) + Logistic Regression gives a scam probability.
3. `src/search_engine.py`: adds up the evidence as a state-space search (BFS, DFS, UCS, Greedy, A*).
4. `server.py` + `web/index.html`: Flask API, web page and SQLite history.

## Run
```
pip install -r requirements.txt
python src/evaluate.py
python server.py
```
Open http://localhost:5000

## Results
97.52% accuracy on 161 messages (86 scam, 75 safe), 5-fold: each message is scored by a model not trained on it.
The rules and weights were tuned on the same data, so accuracy on new messages is expected to be lower.

## Limitations
Small dataset, hand-written rules, runs locally only.