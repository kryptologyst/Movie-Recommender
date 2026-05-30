import streamlit as st
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_movie_data
from src.model import MovieRecommender

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommender")
st.markdown("Content-based recommendations using TF-IDF and cosine similarity.")

df = load_movie_data()
recommender = MovieRecommender()
recommender.fit(df)

tab1, tab2 = st.tabs(["Similar Movies", "Browse by Genre"])

with tab1:
    st.subheader("Find Movies Similar To...")
    movie_list = sorted(df["title"].tolist())
    selected = st.selectbox("Choose a movie", movie_list)
    n_recs = st.slider("Number of recommendations", 5, 20, 10)
    if st.button("Get Recommendations", type="primary"):
        results = recommender.recommend_by_title(selected, n=n_recs)
        st.dataframe(
            results.style.format({"similarity": "{:.1%}"}),
            use_container_width=True,
        )

with tab2:
    st.subheader("Browse by Genre & Rating")
    all_genres = sorted(set(
        g.strip() for genres in df["genres"].dropna() for g in genres.split()
    ))
    c1, c2 = st.columns(2)
    with c1:
        genre = st.selectbox("Genre", all_genres)
    with c2:
        min_rating = st.slider("Minimum Rating", 0.0, 10.0, 7.0, 0.5)
    if st.button("Browse", type="primary"):
        results = recommender.recommend_by_preferences(genre=genre, min_rating=min_rating, n=20)
        st.dataframe(results, use_container_width=True)
