# ✈️ Real-Time Airline Tweet Sentiment Analyzer

**Is your airline having a bad day? Find out one tweet at a time.**

This project reads airline tweets, labels each one **positive**, **neutral** or **negative**, and raises an alert when complaints spike.

![Live dashboard raising an alert](screenshots/6.png)

## ✨ Highlights

- 🔴 **Live dashboard** with running counts, a chart and the latest tweets
- 🚨 **Spike alert** based on a sliding window of the last 10 tweets
- ⚡ **About 2 ms per prediction** on our laptop
- ⌨️ **Try your own text** and see the label and confidence
- 🪶 **Lightweight**: TF-IDF and Logistic Regression, no GPU needed

## 🧠 How it works

```mermaid
flowchart LR
    A[Tweet] --> B[Clean] --> C[TF-IDF] --> D[Logistic Regression] --> E[Dashboard and alert]
```

1. **Clean:** lowercase, then remove links, mentions, punctuation, digits and stopwords. Negations such as "not" are kept.
2. **Vectorize:** TF-IDF on single words and word pairs (10,832 features).
3. **Classify:** Logistic Regression with balanced class weights, `C=1` chosen on the validation set.
4. **Monitor:** if the negative share of the last 10 tweets reaches the threshold, the alert fires.

## 🚀 Quick start

Needs Python 3.10 or newer.

```bash
git clone https://github.com/SUUKRAT-183/Airline-Tweet-Sentiment-Analyzer.git
cd Airline-Tweet-Sentiment-Analyzer
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

`train.py` reads `data/Tweets.csv` and `my_sentences.txt`, then writes the model, charts and results to `outputs/`.

## 📊 Dataset

[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) by CrowdFlower, obtained through the GitHub mirror `satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-`.

| Negative | Neutral | Positive | Total |
|---:|---:|---:|---:|
| 9,178 | 3,099 | 2,363 | 14,640 |

After removing empty and duplicate tweets, 13,991 remain, split 70 / 15 / 15 into train, validation and test.

## 🎯 Results

| Data | Accuracy |
|---|---:|
| Training | 89.3% |
| Validation | 76.6% |
| **Unseen test** | **77.4%** |
| Always guessing "negative" (test) | 64.5% |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Negative | 0.89 | 0.83 | 0.86 |
| Neutral | 0.56 | 0.64 | 0.60 |
| Positive | 0.67 | 0.72 | 0.69 |

<p>
  <img src="outputs/confusion.png" width="48%" alt="Confusion matrix">
  <img src="outputs/learning_curve.png" width="48%" alt="Learning curve">
</p>

## 🧪 Where it breaks

| Input | Model says | Why it matters |
|---|---|---|
| "Oh great, another three hour delay. Just what I wanted" | positive | Misses sarcasm |
| "The flight was not bad at all" | negative | Struggles with negation |
| "I love eating mangoes in summer" | positive | Labels off-topic text anyway |

## 🖼️ Screenshots

| Live stream | Latest tweets |
|---|---|
| ![Stream](screenshots/1.png) | ![Table](screenshots/2.png) |
| **Positive** | **Negative** |
| ![Positive](screenshots/3.png) | ![Negative](screenshots/4.png) |

## 📁 Project structure

```
├── app.py              # Streamlit dashboard
├── train.py            # EDA, training, evaluation, experiments
├── common.py           # Text cleaning shared by both
├── data/               # Dataset
├── outputs/            # Model, charts, results
├── screenshots/        # Dashboard captures
└── my_sentences.txt    # Custom test sentences
```

## ⚠️ Limitations and next steps

- The live feed **replays unseen test tweets**. It is not connected to Twitter/X.
- The model overfits (89.3% training vs 76.6% validation).
- Possible next steps: stronger regularisation, a transformer model, and a real streaming source.

## 👥 Team

**Suukrat Agrawal** and **Krishu Shahu**
Experiential Learning Component: Real-Time Data Analysis, Thapar Institute of Engineering & Technology
