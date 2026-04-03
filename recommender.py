"""
IMDb Movie Recommendation Engine
TF-IDF + Cosine Similarity based content recommender.
"""

import re
import logging
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# Download NLTK data (runs once)
for pkg in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    """Lowercase, remove special chars, stop words, and lemmatize."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in STOP_WORDS and len(tok) > 2
    ]
    return " ".join(tokens)


class MovieRecommender:
    """
    Content-based movie recommender using TF-IDF + Cosine Similarity.

    Usage:
        rec = MovieRecommender("imdb_movies_2024.csv")
        results = rec.recommend("A hero battles dark forces", top_n=5)
    """

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = pd.DataFrame()
        self.tfidf_matrix = None
        self.vectorizer = None
        self._load_and_fit()

    def _load_and_fit(self):
        logger.info("Loading dataset from '%s' ...", self.csv_path)
        df = pd.read_csv(self.csv_path)

        # Normalize column names
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        required = {"movie_name", "storyline"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV must have columns {required}. Found: {list(df.columns)}")

        df.dropna(subset=["movie_name", "storyline"], inplace=True)
        df.drop_duplicates(subset=["movie_name"], inplace=True)
        df.reset_index(drop=True, inplace=True)

        logger.info("Cleaning storylines ...")
        df["cleaned_storyline"] = df["storyline"].apply(clean_text)
        self.df = df

        logger.info("Fitting TF-IDF on %d movies ...", len(df))
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(df["cleaned_storyline"])
        logger.info("Model ready. Shape: %s", self.tfidf_matrix.shape)

    def recommend(self, input_storyline, top_n=5, exclude_exact=True):
        """
        Return top-N movies similar to input_storyline.
        Returns a DataFrame with: movie_name, storyline, similarity_score
        """
        if self.vectorizer is None:
            raise RuntimeError("Model not fitted.")

        cleaned = clean_text(input_storyline)
        if not cleaned.strip():
            raise ValueError("Input storyline is empty after cleaning.")

        input_vec = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(input_vec, self.tfidf_matrix).flatten()
        ranked = np.argsort(scores)[::-1]

        results = []
        for idx in ranked:
            if len(results) >= top_n:
                break
            if exclude_exact and self.df.loc[idx, "storyline"].strip() == input_storyline.strip():
                continue
            results.append({
                "movie_name": self.df.loc[idx, "movie_name"],
                "storyline": self.df.loc[idx, "storyline"],
                "similarity_score": round(float(scores[idx]), 4),
            })

        return pd.DataFrame(results)

    def get_dataframe(self):
        return self.df.copy()

    def top_tfidf_terms(self, top_k=20):
        mean_tfidf = np.asarray(self.tfidf_matrix.mean(axis=0)).flatten()
        terms = self.vectorizer.get_feature_names_out()
        return (
            pd.DataFrame({"term": terms, "mean_tfidf": mean_tfidf})
            .sort_values("mean_tfidf", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )


if __name__ == "__main__":
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "imdb_movies_2024.csv"
    rec = MovieRecommender(csv_file)
    test = "A young hero discovers hidden powers and battles an ancient evil."
    print("\n--- Test Recommendation ---")
    print(rec.recommend(test, top_n=5).to_string(index=False))
