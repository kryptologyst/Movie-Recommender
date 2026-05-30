import typer
import sys
from loguru import logger

from .config import settings
from .data import load_movie_data
from .model import MovieRecommender
from .visualizer import RecommenderVisualizer

app = typer.Typer(help="Movie Recommender CLI")
logger.remove()
logger.add(sys.stderr, level=settings.log_level)


@app.command()
def recommend(
    title: str = typer.Option(..., help="Movie title to base recommendations on"),
    n: int = typer.Option(10, help="Number of recommendations"),
):
    logger.info(f"Finding movies similar to: {title}")
    df = load_movie_data()
    recommender = MovieRecommender()
    recommender.fit(df)
    results = recommender.recommend_by_title(title, n=n)
    for _, row in results.iterrows():
        logger.info(f"  {row['title']} ({row['genres']}) — {row['similarity']:.2%}")


@app.command()
def by_genre(
    genre: str = typer.Option(..., help="Genre to filter by"),
    min_rating: float = typer.Option(7.0, help="Minimum rating"),
    n: int = typer.Option(10, help="Number of results"),
):
    logger.info(f"Top {genre} movies (rating >= {min_rating}):")
    df = load_movie_data()
    recommender = MovieRecommender()
    recommender.fit(df)
    results = recommender.recommend_by_preferences(genre=genre, min_rating=min_rating, n=n)
    for _, row in results.iterrows():
        logger.info(f"  {row['title']} — {row['vote_average']:.1f}★")


if __name__ == "__main__":
    app()
