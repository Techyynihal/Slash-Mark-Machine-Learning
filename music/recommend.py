"""Rank unseen tracks using play counts, similar listeners and genre preferences."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).parent


def rank(catalog, history, user, favorites=()):
    if catalog.track.duplicated().any() or catalog.isna().any().any():
        raise ValueError("Expected complete catalog with unique track names")
    if not history.track.isin(catalog.track).all():
        raise ValueError("Unknown track in history")
    if history.isna().any().any() or not np.isfinite(history.plays).all() or (history.plays <= 0).any():
        raise ValueError("Check listener IDs and positive play counts")
    items = catalog.set_index("track")
    genre = pd.get_dummies(items.genre, dtype=float)
    if set(favorites) - set(genre.columns):
        raise ValueError("Unknown genre. Choose from " + ", ".join(genre.columns))
    plays = history.pivot_table(index="user", columns="track", values="plays",
                                aggfunc="sum", fill_value=0).reindex(columns=items.index, fill_value=0)
    matrix = np.log1p(plays.to_numpy())
    seen = np.zeros(len(items), dtype=bool)
    profile = np.zeros(genre.shape[1])
    peers = np.zeros(len(items))
    if user in plays.index:
        i = plays.index.get_loc(user)
        seen = matrix[i] > 0
        weights = cosine_similarity(matrix[i:i+1], matrix)[0]
        weights[i] = 0
        peers = weights @ matrix
        profile = matrix[i] @ genre.to_numpy()
    profile = profile / max(1, profile.sum()) + genre.columns.isin(favorites)
    content = genre.to_numpy() @ profile
    popular = matrix.sum(axis=0)

    def scaled(values):
        return values / max(1, values.max())

    items["score"] = .5*scaled(peers) + .4*scaled(content) + .1*scaled(popular)
    return items.loc[~seen].sort_values("score", ascending=False, kind="stable")


def evaluate(catalog, history):
    # Hold out one distinct interaction per listener at once.
    held = history.sample(frac=1, random_state=42).groupby("user").head(1)
    train = history.drop(held.index)
    hits = [row.track in rank(catalog, train, row.user).head(3).index
            for row in held.itertuples()]
    print(f"Demo hit rate @3: {sum(hits)}/{len(hits)} listeners")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("user")
    parser.add_argument("--genre", action="append", default=[])
    parser.add_argument("--catalog", default=HERE / "catalog.csv")
    parser.add_argument("--history", default=HERE / "history.csv")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    try:
        catalog = pd.read_csv(args.catalog)
        history = pd.read_csv(args.history, dtype={"user": str})
        ranked = rank(catalog, history, args.user, args.genre)
        if ranked.empty:
            print("All tracks have been heard.")
            return
        print(ranked.head(5).round(3).to_string())
        for key in ["album", "playlist"]:
            print(key.title(), " / ".join(ranked.groupby(key).score.mean().nlargest(2).index))
        if args.evaluate:
            evaluate(catalog, history)
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
