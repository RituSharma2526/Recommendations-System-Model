"""
Evaluate_Recommender.py

Adds an evaluation layer to the user-based collaborative filtering
recommender in Recommendation_System.py.

Why this exists
----------------
The original script can PRODUCE recommendations, but had no way to
MEASURE whether they were any good. This script:

  1. Splits each user's reordered purchases into train/test (per-user,
     time-aware split — a user's most recent reorders become the test set).
  2. Rebuilds the user-item matrix and cosine similarity from TRAIN only,
     so the model never sees test data (avoids leakage).
  3. Generates top-K recommendations for each test user from the
     train-only model.
  4. Compares those recommendations to what the user actually reordered
     in the held-out test period, using Precision@K and Recall@K.
  5. Compares the CF model against a simple "most popular products"
     baseline, so you can show the CF approach adds value.

Run:
    cd "Retail recommendation system/Notebooks"
    python Evaluate_Recommender.py
"""

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

K = 5          # how many recommendations to generate per user
TEST_FRACTION = 0.2   # fraction of each user's reordered items held out for testing
RANDOM_SEED = 42

DATA_PATH = "../Dataset/instacart_processed.csv"


def load_data(path=DATA_PATH):
    data = pd.read_csv(path)
    # We only care about actual reorders as the "positive" signal,
    # matching what the original script uses to build the user-item matrix.
    reorders = data[data["reordered"] == 1].copy()
    return data, reorders


def train_test_split_per_user(reorders, test_fraction=TEST_FRACTION, seed=RANDOM_SEED):
    """
    Time-aware split: for each user, their LAST test_fraction of orders
    (by order_number) become the test set, the rest become train.
    This is more realistic than a random split, since it mimics
    "can we predict what the user reorders next."
    """
    reorders = reorders.sort_values(["user_id", "order_number"])

    train_rows = []
    test_rows = []

    for user_id, group in reorders.groupby("user_id"):
        n = len(group)
        if n < 5:
            # too few interactions to meaningfully hold anything out —
            # keep the whole user in train only
            train_rows.append(group)
            continue
        cutoff = int(np.ceil(n * (1 - test_fraction)))
        train_rows.append(group.iloc[:cutoff])
        test_rows.append(group.iloc[cutoff:])

    train_df = pd.concat(train_rows, ignore_index=True)
    test_df = pd.concat(test_rows, ignore_index=True) if test_rows else pd.DataFrame(columns=reorders.columns)
    return train_df, test_df


def build_similarity(train_df):
    """
    Build a sparse user-item matrix (rows=users, cols=products) from
    TRAIN data and compute user-user cosine similarity.
    Uses a sparse matrix instead of a dense pivot table — with 5000
    users x ~29000 products a dense float64 matrix is over 1GB;
    sparse keeps this fast and light.
    """
    users = train_df["user_id"].astype("category")
    products = train_df["product_name"].astype("category")

    user_codes = users.cat.codes
    product_codes = products.cat.codes

    n_users = len(users.cat.categories)
    n_products = len(products.cat.categories)

    # value = 1 if user reordered that product at least once in train
    matrix = csr_matrix(
        (np.ones(len(train_df)), (user_codes, product_codes)),
        shape=(n_users, n_products),
    )

    user_similarity = cosine_similarity(matrix)

    return matrix, user_similarity, users.cat.categories, products.cat.categories


def recommend_for_user(user_idx, matrix, user_similarity, product_categories,
                        popular_products, k=K, n_similar_users=5):
    """
    Recommend top-k products for a single user (by matrix row index)
    using their most similar users' train-set purchases.
    Falls back to popular products if the user has no train history
    (cold start).
    """
    if matrix[user_idx].nnz == 0:
        return list(popular_products[:k])

    sims = user_similarity[user_idx].copy()
    sims[user_idx] = -1  # exclude self
    top_similar_idx = np.argsort(sims)[::-1][:n_similar_users]

    # sum up purchases of similar users, weighted by similarity
    scores = np.asarray(matrix[top_similar_idx].sum(axis=0)).ravel()

    # NOTE: we deliberately do NOT exclude products the user already bought.
    # This is a REORDER-prediction task (Instacart's own framing): the goal
    # is to predict which previously-purchased products the user buys again,
    # not to surface novel/undiscovered items. Excluding already-bought
    # products (a common CF convention for "discovery" recommenders) turned
    # out to make Precision@5 collapse to ~0.014, because ~75-80% of what
    # users reorder is stuff they've bought before. Boost items the user has
    # personally bought before, since a reorder is by definition a repeat.
    own_purchases = matrix[user_idx].nonzero()[1]
    if len(own_purchases) > 0:
        scores[own_purchases] += scores.max() + 1  # prioritize the user's own repeat items

    top_product_idx = np.argsort(scores)[::-1][:k]
    top_product_idx = [i for i in top_product_idx if scores[i] > 0]

    if not top_product_idx:
        return list(popular_products[:k])

    return [product_categories[i] for i in top_product_idx]


def precision_recall_at_k(recommended, relevant, k):
    if not relevant:
        return None, None
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(relevant))
    precision = hits / k
    recall = hits / len(relevant)
    return precision, recall


def evaluate():
    print("Loading data...")
    data, reorders = load_data()

    print("Splitting train/test per user (time-aware)...")
    train_df, test_df = train_test_split_per_user(reorders)
    print(f"Train interactions: {len(train_df)}, Test interactions: {len(test_df)}")

    print("Building user-item matrix and similarity (train only)...")
    matrix, user_similarity, user_categories, product_categories = build_similarity(train_df)

    popular_products = train_df["product_name"].value_counts().index.tolist()

    user_id_to_idx = {uid: i for i, uid in enumerate(user_categories)}

    # ground truth: what each test user actually reordered in the held-out period
    test_truth = test_df.groupby("user_id")["product_name"].apply(list).to_dict()

    cf_precisions, cf_recalls = [], []
    pop_precisions, pop_recalls = [], []

    print(f"Evaluating on {len(test_truth)} users with held-out interactions...")
    for user_id, relevant in test_truth.items():
        if user_id not in user_id_to_idx:
            continue  # user had no train history at all (shouldn't happen given n<5 rule, but safe)
        user_idx = user_id_to_idx[user_id]

        cf_recs = recommend_for_user(user_idx, matrix, user_similarity,
                                      product_categories, popular_products, k=K)
        p, r = precision_recall_at_k(cf_recs, relevant, K)
        if p is not None:
            cf_precisions.append(p)
            cf_recalls.append(r)

        pop_recs = popular_products[:K]
        p2, r2 = precision_recall_at_k(pop_recs, relevant, K)
        if p2 is not None:
            pop_precisions.append(p2)
            pop_recalls.append(r2)

    print("\n--- Results ---")
    print(f"Users evaluated: {len(cf_precisions)}")
    print(f"\nCollaborative Filtering (User-Based):")
    print(f"  Precision@{K}: {np.mean(cf_precisions):.4f}")
    print(f"  Recall@{K}:    {np.mean(cf_recalls):.4f}")
    print(f"\nBaseline (Most Popular Products):")
    print(f"  Precision@{K}: {np.mean(pop_precisions):.4f}")
    print(f"  Recall@{K}:    {np.mean(pop_recalls):.4f}")

    lift = (np.mean(cf_precisions) / np.mean(pop_precisions) - 1) * 100 if np.mean(pop_precisions) > 0 else float("nan")
    print(f"\nCF vs. Popularity-baseline precision lift: {lift:.1f}%")

    return {
        "cf_precision": float(np.mean(cf_precisions)),
        "cf_recall": float(np.mean(cf_recalls)),
        "baseline_precision": float(np.mean(pop_precisions)),
        "baseline_recall": float(np.mean(pop_recalls)),
        "users_evaluated": len(cf_precisions),
    }


if __name__ == "__main__":
    evaluate()
