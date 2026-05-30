import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger
from typing import Optional
import joblib


class MovieRecommender:
    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, stop_words="english",
        )
        self.tfidf_matrix = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.similarity_matrix = None

    def fit(self, movies_df: pd.DataFrame, content_col: str = "combined_features") -> "MovieRecommender":
        self.movies_df = movies_df.reset_index(drop=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.movies_df[content_col].fillna("")
        )
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        logger.info(
            f"Recommender fitted: {len(self.movies_df)} movies, "
            f"{self.tfidf_matrix.shape[1]} features"
        )
        return self

    def recommend_by_title(
        self, title: str, n: int = 10,
    ) -> pd.DataFrame:
        idx = self._find_movie_idx(title)
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1 : n + 1]
        movie_indices = [i for i, _ in sim_scores]
        scores = [s for _, s in sim_scores]
        result = self.movies_df.iloc[movie_indices].copy()
        result["similarity"] = scores
        return result[["title", "genres", "similarity"]]

    def recommend_by_preferences(
        self, genre: str = None, min_rating: float = 0, n: int = 10,
    ) -> pd.DataFrame:
        df = self.movies_df.copy()
        if genre:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]
        if min_rating > 0:
            df = df[df["vote_average"] >= min_rating]
        return df.sort_values("popularity", ascending=False).head(n)[
            ["title", "genres", "vote_average", "popularity"]
        ]

    def _find_movie_idx(self, title: str) -> int:
        matches = self.movies_df[
            self.movies_df["title"].str.contains(title, case=False, na=False)
        ]
        if len(matches) == 0:
            raise ValueError(f"No movie found matching '{title}'")
        return matches.index[0]

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "tfidf_matrix": self.tfidf_matrix,
                "movies_df": self.movies_df,
                "similarity_matrix": self.similarity_matrix,
            },
            path,
        )

    def load(self, path: str) -> None:
        data = joblib.load(path)
        self.vectorizer = data["vectorizer"]
        self.tfidf_matrix = data["tfidf_matrix"]
        self.movies_df = data["movies_df"]
        self.similarity_matrix = data["similarity_matrix"]
