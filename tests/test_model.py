import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import MovieRecommender
from src.data import load_movie_data


class TestMovieRecommender:
    @pytest.fixture
    def df(self):
        return load_movie_data()

    @pytest.fixture
    def fitted(self, df):
        rec = MovieRecommender()
        rec.fit(df)
        return rec

    def test_fit(self, fitted, df):
        assert fitted.tfidf_matrix is not None
        assert fitted.similarity_matrix.shape == (len(df), len(df))

    def test_recommend_by_title(self, fitted, df):
        title = df["title"].iloc[0]
        results = fitted.recommend_by_title(title, n=5)
        assert len(results) <= 5
        assert "similarity" in results.columns

    def test_recommend_by_genre(self, fitted):
        results = fitted.recommend_by_preferences(genre="Action", n=5)
        assert len(results) <= 5

    def test_recommend_by_rating(self, fitted):
        results = fitted.recommend_by_preferences(min_rating=8.0, n=5)
        assert len(results) <= 5

    def test_unknown_title_raises(self, fitted):
        with pytest.raises(ValueError):
            fitted.recommend_by_title("zzz_nonexistent_movie_xyz")

    def test_similarity_range(self, fitted, df):
        title = df["title"].iloc[0]
        results = fitted.recommend_by_title(title, n=5)
        assert all(0 <= s <= 1 for s in results["similarity"])
