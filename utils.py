"""Shared text-cleaning code, used by train.py and app.py (keeps training and prediction identical)."""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for pkg in ("stopwords", "wordnet", "omw-1.4"):
    nltk.download(pkg, quiet=True)

STOP = set(stopwords.words("english"))
LEMMA = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Lowercase, remove source giveaways/urls/punctuation, drop stopwords, lemmatize."""
    text = str(text).lower()
    text = re.sub(r"\breuters\b", " ", text)       # label leakage in the ISOT dataset
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [LEMMA.lemmatize(t) for t in text.split() if t not in STOP and len(t) > 2]
    return " ".join(tokens)
