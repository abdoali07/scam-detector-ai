import os
import sys
import html
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
from preprocessor import extract_features
from search_engine import ScamSearchProblem, run_bfs, run_dfs, run_ucs, run_greedy, run_astar

st.set_page_config(page_title="كاشف الرسائل الاحتيالية", page_icon="🛡️", layout="centered")

st.markdown("""<style>
.stApp {direction: rtl; text-align: right;}
.hero {background: linear-gradient(135deg,#1e3a8a,#0f766e); color:#fff; padding:28px; border-radius:18px; text-align:center; margin-bottom:18px;}
.hero h1 {color:#fff; font-size:2rem; margin:0; padding:0;}
.hero p {margin:8px 0 0; opacity:.9;}
.result {padding:20px; border-radius:16px; text-align:center; color:#fff; margin:12px 0;}
.scam {background:linear-gradient(135deg,#b91c1c,#7f1d1d);}
.safe {background:linear-gradient(135deg,#15803d,#14532d);}
.result b {font-size:1.7rem; display:block;}
.bar {background:rgba(255,255,255,.25); border-radius:99px; height:12px; margin-top:12px; overflow:hidden;}
.bar div {background:#fff; height:100%;}
.box {border:1px solid rgba(128,128,128,.35); border-radius:12px; padding:10px 14px; margin:6px 0;}
.stButton button {width:100%; border-radius:10px;}
</style>
<div class="hero"><h1>🛡️ كاشف الرسائل الاحتيالية</h1>
<p>افحص أي رسالة بالعربي أو الفرانكو أو الإنجليزي</p></div>""", unsafe_allow_html=True)

df = pd.read_csv("data/messages.csv", header=None, names=["text", "label", "category"])


def show_analysis(text, true_label=None):
    features = extract_features(text)
    problem = ScamSearchProblem(features)
    results = [f(problem) for f in (run_bfs, run_dfs, run_ucs, run_greedy, run_astar)]
    final = results[-1]
    css, title = ("scam", "🚨 رسالة احتيالية") if final["is_scam"] else ("safe", "✅ رسالة آمنة")
    risk = final["risk_score"]
    st.markdown(f'<div class="result {css}"><b>{title}</b>نسبة الخطورة: {risk}%'
                f'<div class="bar"><div style="width:{risk}%"></div></div></div>', unsafe_allow_html=True)

    if true_label is not None:
        ok = int(final["is_scam"]) == true_label
        st.caption("✅ القرار مطابق للتصنيف في الداتا" if ok else "❌ القرار مخالف للتصنيف في الداتا")

    st.markdown("##### 🔍 الأدلة")
    for reason in features["reasons"] or ["لم يتم العثور على علامات مشبوهة بالقواعد"]:
        st.markdown(f'<div class="box">{html.escape(reason)}</div>', unsafe_allow_html=True)

    with st.expander("⚙️ تفاصيل خوارزميات البحث"):
        st.dataframe(pd.DataFrame([{
            "الخوارزمية": r["algorithm"], "نسبة الخطر": r["risk_score"],
            "التكلفة": r["cost"], "العقد المفحوصة": r["visited_nodes"],
        } for r in results]), hide_index=True)
        st.caption("خطوات A*: " + " ← ".join(final["steps"]))


def set_message(value):
    st.session_state["msg"] = value


tab_check, tab_data, tab_bench = st.tabs(["✍️ افحص رسالة", "📂 رسائل الداتا", "📊 مقارنة الخوارزميات"])

with tab_check:
    examples = {
        "مثال نصب": "مبروك كسبت 5000 جنيه! ابعت صورة البطاقة على 01012345678",
        "مثال فرانكو": "7esabak et2afal, edkhol 3al link http://bit.ly/x1",
        "مثال آمن": "كود التحقق الخاص بك هو 894120 لا تشاركه مع احد",
    }
    for col, (name, value) in zip(st.columns(3), examples.items()):
        col.button(name, on_click=set_message, args=(value,))
    text = st.text_area("اكتب أو الصق الرسالة هنا", key="msg", height=130)
    if st.button("🔎 فحص الرسالة", type="primary"):
        if text.strip():
            show_analysis(text)
        else:
            st.warning("اكتب رسالة الأول")

with tab_data:
    choice = st.radio("النوع", ["الكل", "نصب", "آمنة"], horizontal=True)
    data = df if choice == "الكل" else df[df["label"] == (1 if choice == "نصب" else 0)]
    st.caption(f"عدد الرسائل: {len(data)}")
    index = st.selectbox("اختر رسالة", data.index,
                         format_func=lambda i: f"#{i + 1} - {df.loc[i, 'text'][:50]}")
    st.markdown(f'<div class="box" dir="auto">{html.escape(df.loc[index, "text"])}</div>',
                unsafe_allow_html=True)
    show_analysis(df.loc[index, "text"], true_label=int(df.loc[index, "label"]))

with tab_bench:
    st.write("الخوارزميات الخمسة بتوصل لنفس القرار، والفرق بينها في عدد العقد المفحوصة.")
    if os.path.exists("models/benchmark_results.csv"):
        st.dataframe(pd.read_csv("models/benchmark_results.csv"), hide_index=True)
    if os.path.exists("models/algorithm_comparison.png"):
        st.image("models/algorithm_comparison.png")
    if os.path.exists("figures/04_path_cost_and_nodes.png"):
        st.image("figures/04_path_cost_and_nodes.png")