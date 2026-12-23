"""
generate_data.py
Builds the two files the website loads, from movies.csv:
  movies_data.json  - the cleaned movie list
  model.json        - trained neural network weights and test metrics
Run this again after changing movies.csv or the model.
"""

import json

from recommender import (LIKE_THRESHOLD, MIN_VOTES, NN_FEATURES, load_movies, fit_mlp)


def export_movies(df, path="movies_data.json"):
    movies = [{
        "id": int(r.id), "title": r.title, "genre": r.genre,
        "rating": float(r.rating), "votes": int(r.vote_count),
        "runtime": int(r.runtime), "year": int(r.year),
        "popularity": float(r.popularity),
        "overview": r.overview if isinstance(r.overview, str) else "",
        "family_friendly": int(r.family_friendly),
    } for r in df.itertuples()]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(movies, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Wrote {path}: {len(movies)} movies")


def export_network(df, features):
    fit = fit_mlp(df, features)
    model, scaler = fit["model"], fit["scaler"]
    print(f"Trained on {', '.join(features)}: accuracy {fit['accuracy']:.1%}")
    return {
        "features": features,
        "min": scaler.data_min_.tolist(),
        "range": scaler.data_range_.tolist(),
        "weights": [w.tolist() for w in model.coefs_],
        "biases": [b.tolist() for b in model.intercepts_],
        "metrics": {k: round(float(fit[k]), 4)
                    for k in ("accuracy", "precision", "recall", "baseline")},
        "test_size": len(fit["y_test"]),
    }


def main():
    df = load_movies()
    export_movies(df)
    payload = {
        "genres": sorted(df["genre"].unique()),
        "threshold": LIKE_THRESHOLD,
        "min_votes": MIN_VOTES,
        "full": export_network(df, NN_FEATURES),
        "no_rating": export_network(df, [f for f in NN_FEATURES if f != "rating"]),
    }
    with open("model.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print("Wrote model.json")


if __name__ == "__main__":
    main()
