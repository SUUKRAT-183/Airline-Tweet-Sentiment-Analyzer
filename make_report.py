import glob, json, re
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table)

R = json.load(open("outputs/results.json"))
S = getSampleStyleSheet()
story = []


def t(x):
    x = str(x).replace("\U0001F621", "[angry emoji]")
    return escape(x.encode("cp1252", "replace").decode("cp1252"))


def H(x): story.append(Paragraph(t(x), S["Heading1"]))
def h(x): story.append(Paragraph(t(x), S["Heading2"]))
def P(x): story.append(Paragraph(t(x), S["BodyText"]))


def table(rows, widths=None):
    cells = [[Paragraph(t(c), S["BodyText"]) for c in r] for r in rows]
    story.append(Table(cells, colWidths=widths, repeatRows=1,
                       style=[("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
    story.append(Spacer(1, 10))


def picture(path, width=390, max_height=320):
    w, hgt = ImageReader(path).getSize()
    k = min(width / w, max_height / hgt)
    story.append(Image(path, width=w * k, height=hgt * k))


pct = lambda v: f"{100 * v:.1f}%"
values = dict(mean_words=R["length"]["mean"], stopword_share=R["stopword_share"], features=R["features"],
              best_C=R["best_C"], test_accuracy=pct(R["test_accuracy"]), baseline=pct(R["baseline_accuracy"]),
              train_accuracy=pct(R["train_accuracy"]), validation_accuracy=pct(R["validation_accuracy"]),
              latency=f"{R['latency_ms'][0]:.2f}", p95=f"{R['latency_ms'][1]:.2f}")
raw = "".join(l for l in open("observations.txt", encoding="utf-8") if not l.startswith("#"))
parts = re.split(r"^\[(\w+)\]\s*$", raw, flags=re.M)
obs = {k: v.strip().format(**values) for k, v in zip(parts[1::2], parts[2::2])}


def note(key):
    h("Observations")
    for line in obs[key].splitlines():
        P(line)


student = [l.strip() for l in open("student.txt", encoding="utf-8") if l.strip()]
story.append(Paragraph("Real-Time Airline Tweet Sentiment Analyzer", S["Title"]))
P("Experiential Learning Component: Real-Time Data Analysis")
for line in student:
    P(line)
h("Methodology")
P("Pipeline: tweet, cleaning, TF-IDF, Logistic Regression, sentiment, live dashboard with alerts.")

H("Real-Time Concepts Used")
table([["Concept", "In this project"],
       ["Stream vs batch", "Training is batch (all data at once). The dashboard is stream processing (one tweet at a time)."],
       ["Data stream type", "Text event stream (social media posts), simulated by replaying test tweets."],
       ["Pipeline stages", "Ingestion: replay or text box. Filtering and transformation: cleaning and TF-IDF. Processing: Logistic Regression. Visualization: Streamlit."],
       ["Noise and missing values", "Links, mentions and punctuation are removed. Text and label have no missing values. Tweets left empty or duplicated after cleaning are dropped before training."],
       ["Windowing and smoothing", "The negative share is computed over a sliding window of the last 10 tweets, so one negative tweet does not raise an alert."],
       ["Anomaly detection", "A rule-based alert fires when that share reaches the chosen threshold."],
       ["Latency and throughput", "About 1.6 to 2.1 ms per prediction in the dashboard, or roughly 500 to 600 predictions per second of model time. The visible stream is slower because of the delay we set and screen redrawing."],
       ["Event time vs processing time", "The dataset records when each tweet was created (event time). The demo processes tweets in random order at replay time (processing time) and does not use event time."]],
      [120, 330])

H("Module 1: Exploration and Analysis")
table([["Item", "Detail"], ["Dataset", "Twitter US Airline Sentiment (CrowdFlower)"],
       ["Source", "https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment"],
       ["Modality", "Text (social media)"], ["Records", R["rows"]],
       ["Attributes used", "text, airline_sentiment (label), airline"],
       ["Domain", "Social media / airline customer service"],
       ["Classes", ", ".join(f"{k}: {v}" for k, v in R["classes"].items())]], [110, 340])
P(f"Length in words: mean {R['length']['mean']}, median {R['length']['50%']}, "
  f"min {R['length']['min']}, max {R['length']['max']}.")
P(f"Stopwords: {R['stopword_share']}% of tokens. Most common: {', '.join(R['top_stopwords'])}.")
h("Sample sentences")
table([["Sentiment", "Tweet"]] + R["samples"], [80, 370])
for f in ["classes", "lengths", "top_words"]:
    picture(f"outputs/{f}.png")
note("eda")

H("Module 2: Preprocessing")
P("Lowercasing; removal of links, mentions, punctuation, digits and stopwords (negations kept); "
  "tokenization and TF-IDF vectorization. Duplicate and empty tweets removed, leaving "
  f"{R['rows_after_cleaning']} tweets.")
table([["Before", "After"]] + R["clean_examples"], [260, 190])

H("Module 3: Feature Extraction and Model (ML approach)")
P(f"Split (train / validation / test): {' / '.join(map(str, R['split']))}. "
  f"Validation macro F1 for each C: {R['C_search']}.")
note("features")

H("Module 4: Evaluation")
table([["Data", "Accuracy"], ["Training", pct(R["train_accuracy"])], ["Validation", pct(R["validation_accuracy"])],
       ["Unseen test", pct(R["test_accuracy"])]], [150, 100])
table([["Class", "Precision", "Recall", "F1", "Support"]] +
      [[k, f"{v['precision']:.2f}", f"{v['recall']:.2f}", f"{v['f1-score']:.2f}", int(v["support"])]
       for k, v in R["report"].items() if isinstance(v, dict)], [130, 80, 70, 60, 60])
picture("outputs/confusion.png")
picture("outputs/learning_curve.png")
h("Some misclassified test tweets")
table([["Tweet", "Actual", "Predicted"]] + R["errors"], [310, 70, 70])
note("fit")

H("Module 5: Deployment and Real-Time Implementation")
note("deployment")
h("Screenshots")
shots = sorted(p for p in glob.glob("screenshots/*") if p.lower().endswith((".png", ".jpg", ".jpeg")))
for p in shots:
    picture(p, 450, 300)
    story.append(Spacer(1, 10))

H("Module 6: AI Exploration Experiment")
head = [["Input", "Prediction", "Confidence"]]
h("1. Unexpected inputs")
table(head + R["unexpected"], [300, 80, 70])
h("2. My own sentences")
if R["mine"]:
    table([["Input", "Prediction", "Confidence", "Expected"]] + R["mine"], [240, 75, 70, 65])
    P(f"Matched my expectation: {sum(r[1] == r[3] for r in R['mine'])} of {len(R['mine'])}.")
h("3. Modified conditions (first row is the original)")
table(head + R["modified"], [300, 80, 70])
note("experiments")

story.append(PageBreak())
H("Appendix: Code")
for name in ["common.py", "train.py", "app.py"]:
    h(name)
    code = open(name, encoding="utf-8").read().encode("cp1252", "replace").decode("cp1252")
    story.append(Preformatted(code, S["Code"], maxLineLength=80, newLineChars=""))

SimpleDocTemplate("report.pdf", leftMargin=60, rightMargin=60).build(story)
print("Created report.pdf")
if any("YOUR " in l for l in student): print("WARNING: fill in student.txt")
if not R["mine"]: print("WARNING: add your sentences to my_sentences.txt, then run train.py again")
if not shots: print("WARNING: no screenshots in the screenshots folder")
