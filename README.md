# Movie Recommender

**Content-based** movie recommendation system using TF-IDF and cosine similarity.

## Overview

- Downloads TMDB movie dataset with fallback to 20 hand-picked movies
- TF-IDF vectorization of genres + overview text
- Cosine similarity for finding similar movies
- Genre filtering and rating-based browsing
- **Streamlit dashboard** with interactive recommendations

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
# CLI: python -m src.main recommend --title "The Dark Knight"
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

## License

MIT
# Movie-Recommender
