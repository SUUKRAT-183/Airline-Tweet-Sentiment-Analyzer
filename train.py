import json, os, time
from collections import Counter
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from common import STOPWORDS, clean

os.makedirs("outputs", exist_ok=True)
R = {}


def save(name):
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    plt.close()


df = pd.read_csv("data/Tweets.csv")[["text", "airline_sentiment", "airline"]]
R["rows"] = len(df)
R["classes"] = df.airline_sentiment.value_counts().to_dict()
df["words"] = df.text.str.split().str.len()
R["length"] = {k: round(float(v), 1) for k, v in df.words.describe()[["mean", "50%", "min", "max"]].items()}
R["samples"] = [[s, df[df.airline_sentiment == s].text.iloc[0]] for s in ["positive", "neutral", "negative"]]
tokens = " ".join(df.text.str.lower()).split()
R["stopword_share"] = round(100 * sum(t in STOPWORDS for t in tokens) / len(tokens), 1)
R["top_stopwords"] = [w for w, _ in Counter(t for t in tokens if t in STOPWORDS).most_common(10)]

df.airline_sentiment.value_counts().plot.bar(title="Tweets per sentiment", rot=0)
save("classes")
df.words.plot.hist(bins=30, title="Tweet length (words)")
save("lengths")
top = Counter(" ".join(df.text.map(clean)).split()).most_common(20)
pd.Series(dict(top)).sort_values().plot.barh(title="Top 20 words after cleaning")
save("top_words")

df["clean"] = df.text.map(clean)
data = df[df.clean != ""].drop_duplicates("clean")
R["rows_after_cleaning"] = len(data)
R["clean_examples"] = [[t, clean(t)] for t in df.text.iloc[[1, 3, 4]]]

X_tr, X_tmp, y_tr, y_tmp = train_test_split(data.text, data.airline_sentiment, test_size=0.30,
                                            stratify=data.airline_sentiment, random_state=42)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
R["split"] = [len(X_tr), len(X_va), len(X_te)]


def build(C):
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))])


scores = {C: f1_score(y_va, build(C).fit(X_tr, y_tr).predict(X_va), average="macro") for C in [0.1, 0.5, 1, 3, 10]}
best = max(scores, key=scores.get)
R["C_search"] = {str(k): round(v, 3) for k, v in scores.items()}
R["best_C"] = best
model = build(best).fit(X_tr, y_tr)
R["features"] = len(model["tfidf"].vocabulary_)
R["baseline_accuracy"] = accuracy_score(y_te, ["negative"] * len(y_te))

for name, X, y in [("train", X_tr, y_tr), ("validation", X_va, y_va), ("test", X_te, y_te)]:
    R[name + "_accuracy"] = accuracy_score(y, model.predict(X))
pred = model.predict(X_te)
R["report"] = classification_report(y_te, pred, output_dict=True)
ConfusionMatrixDisplay.from_predictions(y_te, pred, cmap="Blues")
plt.title("Confusion matrix (unseen test set)")
save("confusion")

sizes, tr_acc, va_acc = [], [], []
for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
    n = int(len(X_tr) * frac)
    m = build(best).fit(X_tr.iloc[:n], y_tr.iloc[:n])
    sizes.append(n)
    tr_acc.append(accuracy_score(y_tr.iloc[:n], m.predict(X_tr.iloc[:n])))
    va_acc.append(accuracy_score(y_va, m.predict(X_va)))
plt.plot(sizes, tr_acc, "o-", label="Training")
plt.plot(sizes, va_acc, "o-", label="Validation")
plt.xlabel("Training tweets"); plt.ylabel("Accuracy"); plt.title("Learning curve"); plt.legend()
save("learning_curve")

wrong = pd.DataFrame({"text": X_te, "actual": y_te, "predicted": pred}).query("actual != predicted")
R["errors"] = wrong.head(6).values.tolist()


def predict(text):
    p = model.predict_proba([text])[0]
    i = p.argmax()
    return [text, str(model.classes_[i]), round(float(p[i]), 2)]


times = []
for t in X_te.iloc[:200]:
    s = time.perf_counter(); model.predict_proba([t]); times.append((time.perf_counter() - s) * 1000)
R["latency_ms"] = [float(pd.Series(times).mean()), float(pd.Series(times).quantile(0.95))]

R["unexpected"] = [predict(t) for t in [
    "I love eating mangoes in summer",
    "Oh great, another three hour delay. Just what I wanted",
    "The flight was not bad at all",
    "yeh flight bahut late thi yaar",
    "asdfgh qwerty zxcvb"]]
base = "Thank you for the great flight and friendly crew"
R["modified"] = [predict(t) for t in [
    base,
    base + " \U0001F621\U0001F621",
    "thx 4 d gr8 flyt n frndly crew",
    "Thank you for the graet flihgt and freindly crew",
    "THANK YOU FOR THE GREAT FLIGHT AND FRIENDLY CREW!!!",
    "No thank you for the flight and crew"]]
with open("my_sentences.txt", encoding="utf-8") as f:
    mine = [l.strip() for l in f if l.strip() and not l.startswith("#")]
R["mine"] = []
for line in mine:
    expected, text = [x.strip() for x in line.split("|", 1)]
    R["mine"].append(predict(text) + [expected.lower()])

joblib.dump(model, "outputs/model.joblib")
X_te.to_frame().assign(actual=y_te).to_csv("outputs/test_stream.csv", index=False)
json.dump(R, open("outputs/results.json", "w"), indent=1)
print(f"Test accuracy: {R['test_accuracy']:.3f}. Saved to outputs/")
