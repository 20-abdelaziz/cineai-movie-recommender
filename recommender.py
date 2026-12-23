import ast
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Windows may default to an encoding that cannot print emoji
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NN_FEATURES = ["genre_encoded", "rating", "runtime", "popularity", "year"]
LIKE_THRESHOLD = 7.5   # rating at or above this counts as "will like"
MIN_VOTES = 50         # ignore ratings backed by only a handful of votes

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_movies(path="movies.csv"):
    df = pd.read_csv(path)

    # Extract first genre
    df["genre"] = df["genres"].apply(
        lambda x: ast.literal_eval(x)[0]["name"]
        if pd.notnull(x) and len(ast.literal_eval(x)) > 0
        else "Unknown"
    )

    # Rating
    df["rating"] = df["vote_average"]

    # Year
    df["year"] = pd.to_datetime(df["release_date"]).dt.year

    # Family friendly
    family_genres = ["Animation", "Family"]
    df["family_friendly"] = df["genre"].apply(
        lambda g: 1 if g in family_genres else 0
    )

    # Remove missing values
    df = df.dropna(subset=["runtime", "rating", "year"])

    # Convert to numeric
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    # Final cleanup
    df = df.dropna(subset=["runtime", "rating", "year"])

    # Drop placeholder rows (no genre / zero runtime)
    df = df[(df["genre"] != "Unknown") & (df["runtime"] > 0)]

    # Row labels must match positions in the feature matrix
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 2. BUILD FEATURE MATRIX (for cosine similarity)
# ─────────────────────────────────────────────
def build_feature_matrix(df):
    # One column per genre: genres have no natural order, so encoding them as
    # 0, 1, 2... would make alphabetical neighbours look similar.
    genres = pd.get_dummies(df["genre"], dtype=float)
    numeric = MinMaxScaler().fit_transform(df[["rating", "runtime", "popularity", "year"]])
    return np.hstack([genres.values, numeric]), genres.columns.tolist()


# ─────────────────────────────────────────────
# 3. METHOD 1: CONTENT-BASED (Cosine Similarity)
# ─────────────────────────────────────────────
def recommend_cosine(liked_titles, df, features, top_n=5):
    """
    Find movies similar to what the user liked using cosine similarity.
    """
    wanted = {t.casefold() for t in liked_titles}
    liked_indices = np.flatnonzero(df["title"].str.casefold().isin(wanted)).tolist()

    if not liked_indices:
        print("  [!] None of your liked movies found in database.")
        return pd.DataFrame()

    # Average feature vector of liked movies
    user_profile = features[liked_indices].mean(axis=0).reshape(1, -1)

    # Compute similarity with all movies
    sim_scores = cosine_similarity(user_profile, features)[0]

    # Exclude already-liked movies
    sim_scores[liked_indices] = -1

    top_indices = sim_scores.argsort()[::-1][:top_n]
    results = df.iloc[top_indices].copy()
    results["similarity_score"] = sim_scores[top_indices].round(3)
    return results


# ─────────────────────────────────────────────
# 4. METHOD 2: RULE-BASED (Genre + Filters)
# ─────────────────────────────────────────────
def recommend_rule_based(preferred_genres, df, min_rating=6.0,
                          family_only=False, max_runtime=None, top_n=5,
                          min_votes=MIN_VOTES):
    """
    Simple rule-based filter: match genre + apply user constraints.
    """
    wanted = {g.casefold() for g in preferred_genres}
    filtered = df[df["genre"].str.casefold().isin(wanted)].copy()
    filtered = filtered[filtered["vote_count"] >= min_votes]

    if family_only:
        filtered = filtered[filtered["family_friendly"] == 1]

    if max_runtime:
        filtered = filtered[filtered["runtime"] <= max_runtime]

    filtered = filtered[filtered["rating"] >= min_rating]
    filtered = filtered.sort_values(["rating", "vote_count"], ascending=False)

    return filtered.head(top_n)


# ─────────────────────────────────────────────
# 5. NEURAL NETWORK: Predict If User Will Like a Movie
# ─────────────────────────────────────────────
def fit_mlp(df, feature_names=NN_FEATURES):
    """
    Train a small MLP that predicts whether a movie is "likeable".
    'Like' labels are simulated: rating >= LIKE_THRESHOLD.

    Note: with "rating" among the features the network can simply relearn the
    threshold, so its accuracy is close to 100%. evaluate.py also trains it
    without the rating to show how much the other features really explain.
    """
    le = LabelEncoder()
    data = df.copy()
    data["genre_encoded"] = le.fit_transform(data["genre"])

    scaler = MinMaxScaler()
    X = scaler.fit_transform(data[feature_names].values)
    y = (data["rating"] >= LIKE_THRESHOLD).astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "features": list(feature_names),
        "model": model, "scaler": scaler, "encoder": le,
        "y_test": y_test, "y_pred": y_pred,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        # Accuracy of always answering "won't like"
        "baseline": float((y_test == 0).mean()),
    }


def train_neural_network(df):
    fit = fit_mlp(df)
    print(f"\n  [Neural Network] Trained! Test Accuracy: {fit['accuracy']:.0%}")
    return fit["model"], fit["scaler"], fit["encoder"]


def predict_preference(movie_titles, df, model, scaler, le):
    """
    Use neural network to predict preference score for given movies.
    """
    subset = df[df["title"].isin(movie_titles)].copy()
    if subset.empty:
        return subset

    subset["genre_encoded"] = le.transform(subset["genre"])
    X = subset[["genre_encoded", "rating", "runtime", "popularity", "year"]].values
    X_scaled = scaler.transform(X)

    probs = model.predict_proba(X_scaled)[:, 1]
    subset["predicted_like_score"] = probs.round(3)
    return subset.sort_values("predicted_like_score", ascending=False)


# ─────────────────────────────────────────────
# 6. WATCH PLAN BUILDER
# ─────────────────────────────────────────────
def build_watch_plan(recommendations, sessions_per_week=3):
    """
    Spread recommended movies across a week into a simple watch plan.
    """
    days = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    plan = {}
    movie_list = recommendations["title"].tolist()

    chosen_days = days[:sessions_per_week]
    for i, movie in enumerate(movie_list[:sessions_per_week]):
        runtime = recommendations.iloc[i]["runtime"]
        plan[chosen_days[i]] = {"movie": movie, "runtime_min": int(runtime)}

    return plan


# ─────────────────────────────────────────────
# 7. MAIN CLI
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  🎬  CET251 Movie Recommender & Viewing Planner")
    print("=" * 55)

    df = load_movies()
    features, le_feat = build_feature_matrix(df)

    print(f"\n  Loaded {len(df)} movies across {df['genre'].nunique()} genres.")
    print(f"  Genres: {', '.join(sorted(df['genre'].unique()))}")

    # ── Train Neural Network ──
    nn_model, nn_scaler, nn_le = train_neural_network(df)

    # ── User Input ──
    print("\n" + "-" * 55)
    print("  STEP 1: Tell us movies you've liked")
    print("  (Type titles separated by commas, or press Enter to skip)")
    print("-" * 55)
    print("\n  Sample movies in database:")
    print(" ", ", ".join(df["title"].sample(6, random_state=1).tolist()))

    liked_input = input("\n  Your liked movies: ").strip()
    liked_titles = [t.strip() for t in liked_input.split(",")] if liked_input else []

    print("\n" + "-" * 55)
    print("  STEP 2: Your preferred genres")
    print(f"  Options: {', '.join(sorted(df['genre'].unique()))}")
    print("-" * 55)
    genre_input = input("\n  Your genres (comma-separated): ").strip()
    preferred_genres = [g.strip() for g in genre_input.split(",")] if genre_input else df["genre"].unique().tolist()

    print("\n" + "-" * 55)
    print("  STEP 3: Preferences (press Enter to skip each)")
    print("-" * 55)
    family_input = input("\n  Family-friendly only? (yes/no): ").strip().lower()
    family_only = family_input == "yes"

    runtime_input = input("  Max movie runtime in minutes (e.g. 120): ").strip()
    max_runtime = int(runtime_input) if runtime_input.isdigit() else None

    sessions_input = input("  How many movies per week? (1-5): ").strip()
    sessions = int(sessions_input) if sessions_input.isdigit() else 3

    # ── Run Recommendations ──
    print("\n" + "=" * 55)
    print("  📊  RESULTS")
    print("=" * 55)

    # Method 1: Cosine Similarity
    print("\n  ── METHOD 1: Content-Based (Cosine Similarity) ──")
    if liked_titles:
        cosine_recs = recommend_cosine(liked_titles, df, features, top_n=5)
        if not cosine_recs.empty:
            for _, row in cosine_recs.iterrows():
                print(f"  🎥 {row['title']:<35} | {row['genre']:<12} | ⭐ {row['rating']} | Score: {row['similarity_score']}")
        else:
            print("  No cosine recommendations found.")
    else:
        cosine_recs = pd.DataFrame()
        print("  (Skipped — no liked movies provided)")

    # Method 2: Rule-Based
    print("\n  ── METHOD 2: Rule-Based (Genre + Filters) ──")
    rule_recs = recommend_rule_based(
        preferred_genres, df,
        family_only=family_only,
        max_runtime=max_runtime,
        top_n=5
    )
    if not rule_recs.empty:
        for _, row in rule_recs.iterrows():
            print(f"  🎥 {row['title']:<35} | {row['genre']:<12} | ⭐ {row['rating']} | {row['runtime']} min")
    else:
        print("  No rule-based matches found with your filters.")

    # Neural Network Prediction on rule-based results
    if not rule_recs.empty:
        print("\n  ── NEURAL NETWORK: Preference Prediction ──")
        nn_results = predict_preference(rule_recs["title"].tolist(), df, nn_model, nn_scaler, nn_le)
        for _, row in nn_results.iterrows():
            bar_len = int(row['predicted_like_score'] * 10)
            bar = "█" * bar_len + "░" * (10 - bar_len)
            print(f"  {row['title']:<35} [{bar}] {row['predicted_like_score']:.0%}")

    # Watch Plan
    final_recs = rule_recs if not rule_recs.empty else cosine_recs
    if not final_recs.empty:
        print("\n  ── YOUR WEEKLY WATCH PLAN ──")
        plan = build_watch_plan(final_recs, sessions_per_week=sessions)
        for day, info in plan.items():
            print(f"  📅 {day:<12} → {info['movie']} ({info['runtime_min']} min)")

    print("\n" + "=" * 55)
    print("  ✅  Done! Enjoy your movies 🍿")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
