import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = set(ENGLISH_STOP_WORDS) - {"no", "not", "never", "nothing", "cannot", "nor", "none"}


def clean(text):
    text = text.lower()
    text = re.sub(r"http\S+|@\w+|&\w+;", " ", text)
    text = text.replace("\u2019", "'").replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in STOPWORDS and len(w) > 1)
