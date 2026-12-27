import time
import joblib
import pandas as pd
import streamlit as st
from common import clean

st.set_page_config(page_title="Airline Tweet Sentiment", layout="wide")
st.title("Real-Time Airline Tweet Sentiment Analyzer")


@st.cache_resource
def load():
    return joblib.load("outputs/model.joblib"), pd.read_csv("outputs/test_stream.csv")


model, stream = load()


def predict(text):
    start = time.perf_counter()
    probs = model.predict_proba([text])[0]
    ms = (time.perf_counter() - start) * 1000
    i = probs.argmax()
    return model.classes_[i], float(probs[i]), ms


live, manual = st.tabs(["Live stream", "Try your own text"])

with manual:
    text = st.text_area("Type a tweet")
    if st.button("Analyze") and text.strip():
        if not clean(text):
            st.warning("No usable words after cleaning, so no prediction.")
        else:
            label, conf, ms = predict(text)
            st.metric("Sentiment", label, f"confidence {conf:.0%}", delta_color="off")
            st.caption(f"Latency: {ms:.2f} ms")

with live:
    st.write("Simulates a live feed by replaying unseen test tweets one at a time.")
    a, b, c = st.columns(3)
    count = a.slider("Tweets to stream", 20, 200, 60)
    delay = b.slider("Seconds between tweets", 0.05, 2.0, 0.3)
    threshold = c.slider("Alert if negative share of last 10 reaches", 0.5, 1.0, 0.8)
    if st.button("Start stream"):
        box = st.empty()
        rows = []
        for n, text in enumerate(stream.text.sample(count), 1):
            label, conf, ms = predict(text)
            rows.append({"tweet": text, "sentiment": label, "confidence": round(conf, 2), "latency_ms": ms})
            seen = pd.DataFrame(rows)
            share = (seen.sentiment.tail(10) == "negative").mean()
            with box.container():
                x, y, z = st.columns(3)
                x.metric("Processed", n)
                y.metric("Negative (last 10)", f"{share:.0%}")
                z.metric("Average latency", f"{seen.latency_ms.mean():.2f} ms")
                if n >= 10 and share >= threshold:
                    st.error("ALERT: spike in negative tweets")
                st.bar_chart(seen.sentiment.value_counts())
                st.dataframe(seen.iloc[::-1].head(10), hide_index=True)
            time.sleep(delay)
