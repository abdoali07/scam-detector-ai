import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
from preprocessor import extract_features
from search_engine import ScamSearchProblem, run_bfs, run_dfs, run_ucs, run_greedy, run_astar

st.set_page_config(page_title="AI Scam Detector", page_icon="🛡️", layout="wide")
st.title("🛡️ نظام كشف الرسائل الاحتيالية (AI Scam Detection System)")

df = pd.read_csv("data/messages.csv", header=None, names=["text", "label", "category"])
df["label"] = df["label"].astype(int)
df["النوع الفعلي"] = df["label"].map({1: "نصب (Scam)", 0: "آمنة (Safe)"})

tab1, tab2, tab3 = st.tabs([
    "📂 فحص رسائل قاعدة البيانات (161 رسالة)",
    "📊 تقييم ومقارنة الخوارزميات (Benchmark)",
    "✍️ اختبار نص مخصص"
])

def show_analysis(msg_text, true_label=None):
    features = extract_features(msg_text)
    problem = ScamSearchProblem(features)
    results = [run_bfs(problem), run_dfs(problem), run_ucs(problem), run_greedy(problem), run_astar(problem)]
    astar = results[-1]

    c1, c2, c3 = st.columns(3)
    c1.metric("قرار النظام (A*)", astar["verdict"])
    c2.metric("نسبة الخطورة", f"{astar['risk_score']}%")
    if true_label is not None:
        actual = "نصب (SCAM) 🚨" if true_label == 1 else "آمنة (SAFE) ✅"
        match = "✅ تطابق صحيح" if (int(astar["is_scam"]) == true_label) else "❌ خطأ تصنيف"
        c3.metric("التصنيف الفعلي في الداتا", actual, match)

    if features["reasons"]:
        st.markdown("**🔍 أسباب القرار والأدلة المستخرجة:**")
        for r in features["reasons"]:
            st.write(f"- {r}")

    st.markdown("**⚙️ مقارنة مسار وتكلفة الخوارزميات الخمسة:**")
    table = [{
        "الخوارزمية": r["algorithm"],
        "النتيجة": r["verdict"],
        "نسبة الخطر": f"{r['risk_score']}%",
        "التكلفة (Cost)": r["cost"],
        "العقد المفحوصة (Nodes)": r["visited_nodes"],
        "خطوات القرار": " ➔ ".join(r["steps"])
    } for r in results]
    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)

with tab1:
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        filter_type = st.radio("تصفية الرسائل:", ["الكل (161)", "رسائل النصب فقط (86)", "الرسائل الآمنة فقط (75)"])
        filtered_df = df.copy()
        if "النصب" in filter_type:
            filtered_df = df[df["label"] == 1]
        elif "الآمنة" in filter_type:
            filtered_df = df[df["label"] == 0]

        selected_idx = st.selectbox(
            "اختر رقم الرسالة من قاعدة البيانات:",
            filtered_df.index,
            format_func=lambda i: f"رسالة #{i+1} [{filtered_df.loc[i, 'category']}] — {filtered_df.loc[i, 'text'][:45]}..."
        )

    with col_f2:
        row = df.loc[selected_idx]
        st.info(f"**نص الرسالة (#{selected_idx+1}):**\n\n{row['text']}")
        show_analysis(row["text"], true_label=row["label"])

with tab2:
    st.markdown("يوضح هذا القسم أداء الخوارزميات الخمسة على كامل قاعدة البيانات (**161 رسالة**) لإثبات كفاءة خوارزميات البحث الموجه (**A\* / Greedy**) مقارنة بالبحث غير الموجه (**BFS**).")
    if os.path.exists("models/benchmark_results.csv"):
        st.dataframe(pd.read_csv("models/benchmark_results.csv"), use_container_width=True, hide_index=True)
    if os.path.exists("models/algorithm_comparison.png"):
        st.image("models/algorithm_comparison.png", width=650)

with tab3:
    custom_txt = st.text_area("أدخل أي رسالة خارجية لاختبارها:", height=100)
    if st.button("فحص الرسالة") and custom_txt.strip():
        show_analysis(custom_txt)