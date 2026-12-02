import html
import re

from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_STEMMER = SnowballStemmer("english")
_STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"no", "nor", "not", "never"}


def clean_text(value):
    text = html.unescape(str(value or "")).lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    tokens = _TOKEN_RE.findall(text)
    tokens = [_STEMMER.stem(token) for token in tokens if token not in _STOP_WORDS]
    return " ".join(tokens)


def sentiment_category(rating):
    rating = int(rating)
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    return "Positive"


def build_rating_pipeline():
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
    )
    classifier = LinearSVC(class_weight="balanced", random_state=42)
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
