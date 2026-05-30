import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional
from loguru import logger


class RecommenderVisualizer:
    @staticmethod
    def plot_genre_distribution(movies_df, save_path=None):
        all_genres = movies_df["genres"].str.split().explode().value_counts().head(15)
        plt.figure(figsize=(10, 5))
        sns.barplot(x=all_genres.values, y=all_genres.index, palette="viridis")
        plt.xlabel("Count"); plt.title("Top Genres")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    @staticmethod
    def plot_similarity_heatmap(similarity_matrix, titles, n=10, save_path=None):
        plt.figure(figsize=(10, 8))
        subset = similarity_matrix[:n, :n]
        sns.heatmap(subset, xticklabels=titles[:n], yticklabels=titles[:n], cmap="YlOrRd", annot=True, fmt=".2f")
        plt.title("Movie Similarity Matrix")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
