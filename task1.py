import streamlit as st
import pandas as pd
from transformers import pipeline

# load model once
@st.cache_resource
def get_model():
    return pipeline("sentiment-analysis")

model = get_model()

st.set_page_config(page_title="Sentiment Analysis Dashboard", layout="wide")
st.title("Review AI Agent - Customer Sentiment Analysis")

st.write("Paste customer reviews below and click *Analyze*. Each review will be classified as Positive or Negative.")

# text input
reviews_text = st.text_area("Enter reviews (one per line)", height=180)
example_button = st.button("Load Example Reviews")
analyze_button = st.button("Analyze")

# example dataset for demo
if example_button:
    reviews_text = """This product is amazing, I love it!
Terrible experience, I want a refund.
Really good quality and fast delivery.
Worst service I have ever seen.
Excellent value for money.
Disappointing, not as described."""

if analyze_button or example_button:
    reviews = [r.strip() for r in reviews_text.split("\n") if r.strip()]
    
    if not reviews:
        st.warning("Please enter at least one review.")
    else:
        results = model(reviews, truncation=True)

        df = pd.DataFrame({
            "Review": reviews,
            "Sentiment": [r["label"] for r in results],
            "Confidence": [f"{r['score']:.2f}" for r in results]
        })

        # summary
        pos = (df["Sentiment"] == "POSITIVE").sum()
        neg = (df["Sentiment"] == "NEGATIVE").sum()
        total = len(df)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Reviews", total)
        col2.metric("Positive", f"{pos} ({pos/total*100:.1f}%)")
        col3.metric("Negative", f"{neg} ({neg/total*100:.1f}%)")

        st.subheader("Results")
        st.dataframe(df, use_container_width=True)

        st.subheader("Summary Chart")
        st.bar_chart(df["Sentiment"].value_counts())