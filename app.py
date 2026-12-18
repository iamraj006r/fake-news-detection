"""
Live prototype: paste a news headline/article -> Real/Fake prediction.
Local:  streamlit run app.py
Cloud:  deploy this repo on https://share.streamlit.io
"""
import os
import joblib
import pandas as pd
import streamlit as st
from utils import clean_text

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detector")
st.caption("AI/ML project - TF-IDF + Logistic Regression trained on real and fake news articles.")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


bundle = load()
model, tfidf = bundle["model"], bundle["tfidf"]

EXAMPLES = {
    "Real-style example": "The Senate on Tuesday passed a bipartisan spending bill to avert a government shutdown, "
                          "sending the measure to the president after weeks of negotiations between party leaders.",
    "Fake-style example": "BREAKING: Secret documents LEAKED prove politicians are hiding the truth from you! "
                          "Share this before the mainstream media deletes it!!!",
}
if "text" not in st.session_state:
    st.session_state.text = ""

c1, c2 = st.columns(2)
for col, (label, sample) in zip((c1, c2), EXAMPLES.items()):
    if col.button(label):
        st.session_state.text = sample

text = st.text_area("News text", key="text", height=220,
                    placeholder="Paste a headline or full article (longer text works better)...")

if st.button("Check", type="primary"):
    if len(text.split()) < 5:
        st.warning("Please enter at least a sentence.")
    else:
        vec = tfidf.transform([clean_text(text)])
        proba = model.predict_proba(vec)[0]          # [P(fake), P(real)]
        pred = int(proba[1] >= 0.5)
        if pred:
            st.success(f"✅ Likely REAL  ({proba[1]*100:.1f}% confidence)")
        else:
            st.error(f"🚨 Likely FAKE  ({proba[0]*100:.1f}% confidence)")
        st.progress(float(proba[1]), text=f"Probability real: {proba[1]*100:.1f}%")

        # explain: which words pushed the decision
        try:
            names = tfidf.get_feature_names_out()
            contrib = vec.multiply(model.coef_[0]).tocoo()
            top = sorted(zip(contrib.col, contrib.data), key=lambda t: abs(t[1]), reverse=True)[:8]
            if top:
                st.subheader("Words that influenced the result")
                st.dataframe(pd.DataFrame({"word": [names[i] for i, _ in top],
                                           "pushes toward": ["Real" if v > 0 else "Fake" for _, v in top]}),
                             hide_index=True)
        except Exception:
            pass

with st.expander("About / limitations"):
    st.write("This model learns **writing style and vocabulary** from its training data (mostly US political news, "
             "2016-2017). It does **not** verify facts, so treat results as a signal, not a verdict. "
             "Very short headlines and topics outside the training data are less reliable.")
    if os.path.exists("results.csv"):
        st.write("Test-set results:")
        st.dataframe(pd.read_csv("results.csv"))
