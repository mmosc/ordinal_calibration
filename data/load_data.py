"""Load MovieLens-1M ratings and movies tables."""
import pandas as pd
from pathlib import Path


def load_movielens_1m(data_dir=None):
    if data_dir is None:
        project_root = Path(__file__).parent.parent
        data_path = project_root / "dataset_ml-1m"
        if not data_path.exists():
            data_path = Path("dataset_ml-1m")
    else:
        data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_path}")
    ratings_df = pd.read_csv(
        data_path / "ratings.dat",
        sep="::",
        engine="python",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
        encoding="latin-1"
    )
    movies_df = pd.read_csv(
        data_path / "movies.dat",
        sep="::",
        engine="python",
        names=["MovieID", "Title", "Genres"],
        encoding="latin-1"
    )
    ratings_df["Timestamp"] = pd.to_datetime(ratings_df["Timestamp"], unit="s")
    movies_df["Year"] = movies_df["Title"].str.extract(r"\((\d{4})\)")
    movies_df["Year"] = pd.to_numeric(movies_df["Year"], errors="coerce")
    return ratings_df, movies_df
