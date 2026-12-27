# Real-Time Airline Tweet Sentiment Analyzer

Needs Python 3.10 or newer. Open a terminal inside this folder.

1. `python -m pip install -r requirements.txt`
2. Put your name and roll number in `student.txt`.
3. Write 5 or more of your own sentences in `my_sentences.txt`.
4. `python train.py`
5. `python -m streamlit run app.py`
6. Take screenshots of (a) the live stream running, (b) an alert (lower the slider to 0.5),
   (c) one typed sentence with its result. Save them in `screenshots/` as 1.png, 2.png, 3.png.
7. Press Ctrl+C, check `observations.txt`, then run `python make_report.py`.
8. Read `report.pdf` fully before submitting.

Data: Twitter US Airline Sentiment, CrowdFlower, via
https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
(the copy here came from a GitHub mirror: satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-).
