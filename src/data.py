import pandas as pd
import numpy as np
from loguru import logger
import io
import urllib.request
import zipfile


TMDB_URL = "https://raw.githubusercontent.com/rashida048/Some-NLP-Projects/master/movie_dataset.csv"


def _fetch_tmdb_movies() -> pd.DataFrame:
    logger.info("Downloading TMDB movie dataset...")
    try:
        with urllib.request.urlopen(TMDB_URL, timeout=15) as resp:
            df = pd.read_csv(io.BytesIO(resp.read()))
        logger.info(f"Downloaded {len(df)} movies")
        return df
    except Exception:
        logger.warning("Download failed, using sample data")
        return _sample_movies()


def _sample_movies() -> pd.DataFrame:
    movies = [
        ("The Dark Knight", "Action Crime Drama", 9.0, 8.5, "Batman Joker Gotham crime thriller"),
        ("Inception", "Action Sci-Fi Thriller", 8.8, 8.0, "Dream heist subconscious mind thriller"),
        ("Interstellar", "Adventure Drama Sci-Fi", 8.6, 7.9, "Space wormhole time travel science"),
        ("The Matrix", "Action Sci-Fi", 8.7, 8.2, "Virtual reality hacker dystopia kung fu"),
        ("Pulp Fiction", "Crime Drama", 8.9, 8.3, "Crime nonlinear storytelling dark comedy"),
        ("Forrest Gump", "Drama Romance", 8.8, 8.1, "Historical drama life journey romance"),
        ("The Shawshank Redemption", "Drama", 9.3, 8.7, "Prison friendship hope redemption"),
        ("Fight Club", "Drama", 8.8, 8.4, "Fight club anarchy split personality twist"),
        ("Goodfellas", "Biography Crime Drama", 8.7, 8.3, "Mafia crime biography gangster"),
        ("The Godfather", "Crime Drama", 9.2, 8.6, "Mafia family crime drama Corleone"),
        ("Gladiator", "Action Adventure Drama", 8.5, 7.8, "Roman empire revenge gladiator arena"),
        ("Titanic", "Drama Romance", 7.8, 7.5, "Ship disaster romance love story"),
        ("Avatar", "Action Adventure Sci-Fi", 7.8, 7.3, "Alien planet Pandora 3D epic"),
        ("Jurassic Park", "Action Adventure Sci-Fi", 8.1, 7.7, "Dinosaurs theme park science"),
        ("The Avengers", "Action Adventure Sci-Fi", 8.0, 7.6, "Superheroes team Marvel comic"),
        ("Toy Story", "Animation Adventure Comedy", 8.3, 7.9, "Toys come alive Pixar friendship"),
        ("Finding Nemo", "Animation Adventure Comedy", 8.1, 7.7, "Fish ocean adventure father son"),
        ("The Lion King", "Animation Adventure Drama", 8.5, 8.0, "Lion Africa coming of age Disney"),
        ("Schindler's List", "Biography Drama History", 8.9, 8.4, "Holocaust WWII historical drama"),
        ("The Silence of the Lambs", "Crime Drama Thriller", 8.6, 8.2, "Serial killer psychological thriller"),
    ]
    df = pd.DataFrame(movies, columns=["title", "genres", "vote_average", "popularity", "overview"])
    df["combined_features"] = df["genres"] + " " + df["overview"]
    return df


def load_movie_data() -> pd.DataFrame:
    df = _fetch_tmdb_movies()
    if "overview" not in df.columns:
        df["overview"] = ""
    if "combined_features" not in df.columns:
        text_cols = [c for c in ["genres", "overview", "keywords", "tagline"] if c in df.columns]
        df["combined_features"] = df[text_cols].fillna("").agg(" ".join, axis=1)
    required = ["title", "genres", "vote_average", "popularity", "combined_features"]
    for col in required:
        if col not in df.columns:
            if col in ["vote_average", "popularity"]:
                df[col] = 0.0
            else:
                df[col] = ""
    return df[required]
