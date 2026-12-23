"""
evaluate.py
Compares Method 1 (Cosine Similarity) vs Method 2 (Rule-Based)
and shows neural network accuracy.
Run this to see the AI comparison required by the project.
"""

from sklearn.metrics import classification_report

from recommender import (NN_FEATURES, load_movies, build_feature_matrix, fit_mlp,
                         recommend_cosine, recommend_rule_based)


def evaluate():
    print("=" * 60)
    print("  CET251 - AI Method Comparison & Evaluation")
    print("=" * 60)

    df = load_movies()
    features, _ = build_feature_matrix(df)

    # ── Test Case 1 ──
    print("\n📋 TEST CASE 1: Action fan who liked Avatar & John Wick")
    liked = ["Avatar", "John Wick"]
    genres = ["Action", "Thriller"]

    cosine_res = recommend_cosine(liked, df, features, top_n=5)
    rule_res = recommend_rule_based(genres, df, min_rating=7.0, top_n=5)

    print("\n  Cosine Similarity Recommendations:")
    if not cosine_res.empty:
        for _, r in cosine_res.iterrows():
            print(f"    → {r['title']} ({r['genre']}) ⭐{r['rating']} score={r['similarity_score']}")

    print("\n  Rule-Based Recommendations:")
    for _, r in rule_res.iterrows():
        print(f"    → {r['title']} ({r['genre']}) ⭐{r['rating']}")

    overlap = set(cosine_res["title"]) & set(rule_res["title"])
    print(f"\n  Overlap between methods: {len(overlap)} movies → {overlap if overlap else 'none (methods differ!)'}")

    # ── Test Case 2 ──
    print("\n" + "─" * 60)
    print("📋 TEST CASE 2: Family movie night (Animation, short runtime)")
    rule_family = recommend_rule_based(
        ["Animation", "Adventure"], df,
        family_only=True, max_runtime=110, min_rating=6.5, top_n=5
    )
    print("\n  Rule-Based (family filter) Results:")
    for _, r in rule_family.iterrows():
        print(f"    → {r['title']} | {r['runtime']} min | ⭐{r['rating']}")

    # ── Test Case 3 ──
    print("\n" + "─" * 60)
    print("📋 TEST CASE 3: Sci-Fi fan, no liked history (cold start)")
    cold_rule = recommend_rule_based(["Science Fiction"], df, min_rating=7.0, top_n=5)
    print("  Cosine: (no liked movies → no recommendations — expected)")
    print("  Rule-Based:")
    for _, r in cold_rule.iterrows():
        print(f"    → {r['title']} ⭐{r['rating']}")

    # ── Neural Network Evaluation ──
    print("\n" + "─" * 60)
    print("🧠 NEURAL NETWORK EVALUATION")

    no_rating = [f for f in NN_FEATURES if f != "rating"]
    for name, cols in [("All features", NN_FEATURES), ("Without rating", no_rating)]:
        fit = fit_mlp(df, cols)
        print(f"\n  {name}: accuracy {fit['accuracy']:.1%} "
              f"(always guessing \"won't like\" scores {fit['baseline']:.1%})")
        print(classification_report(fit["y_test"], fit["y_pred"], zero_division=0,
                                    target_names=["Won't Like", "Will Like"]))
    print("  The label is derived from the rating, so the first model is only relearning")
    print("  the 7.5 cut-off. The second shows what the other features can explain.")

    # ── Summary Table ──
    print("─" * 60)
    print("📊 METHOD COMPARISON SUMMARY")
    print("─" * 60)
    print(f"  {'Method':<30} {'Needs Liked Movies':<22} {'Filters':<10} {'Ranked'}")
    print(f"  {'Cosine Similarity':<30} {'Yes':<22} {'No':<10} {'By similarity score'}")
    print(f"  {'Rule-Based':<30} {'No':<22} {'Yes':<10} {'By rating'}")
    print(f"  {'Neural Network':<30} {'No':<22} {'No':<10} {'By predicted score'}")
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    evaluate()
