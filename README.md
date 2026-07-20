# Retail Recommendation System

A user-based collaborative filtering recommender built on the Instacart
grocery dataset, with an evaluation layer that measures recommendation
quality against a popularity baseline.

## Project Overview

This project recommends grocery products to users based on their past
purchase history, using **User-Based Collaborative Filtering** on
implicit "reorder" signals. Given a user, it finds the most similar
users (by cosine similarity over shared purchase patterns) and
recommends products those similar users buy.

## Objective

Build a personalized retail recommendation system and **quantitatively
evaluate** it — not just generate recommendations, but measure whether
they beat a naive baseline.

## Dataset

- **Instacart Processed Dataset** — 761,750 order-product interactions
  across 5,000 users and ~28,850 distinct products, with order timing,
  aisle/department metadata, and a `reordered` flag.

## Project Structure

```
Retail recommendation system/
├── Dataset/
│   └── instacart_processed.csv       # raw processed interaction data
├── Notebooks/
│   ├── Recommendation_System.py      # EDA + baseline CF recommender
│   └── Evaluate_Recommender.py       # train/test split + Precision@K, Recall@K
├── Outputs/
│   └── top_10_products.png           # EDA chart
├── Models/                           # (reserved for saved model artifacts)
├── Reports/                          # (reserved for write-ups)
├── Research paper/                   # (reserved for final paper)
└── requirements.txt
```

## Methodology

1. **EDA** — inspect shape, nulls, unique users/products/departments,
   most-purchased products and departments, reorder rate.
2. **User-Item Matrix** — pivot interactions into a sparse user × product
   matrix using the `reordered` signal.
3. **User-User Similarity** — cosine similarity between users' purchase
   vectors.
4. **Recommendation** — for a target user, find the `n` most similar
   users and rank products by how often those users bought them.
5. **Cold Start** — users with no purchase history fall back to the
   globally most popular products.
6. **Evaluation** — a time-aware, per-user train/test split (each user's
   most recent ~20% of reorders held out), Precision@5 and Recall@5,
   benchmarked against a "most popular products" baseline.

## Key Design Decision: Reorders Are Repeats, Not Discovery

An earlier version of the evaluation excluded products a user had
already bought, on the (common, but wrong for this task) assumption
that a recommender should surface new items. Since Instacart's own
task is framed as **reorder prediction** — predicting which
previously-bought products a user buys *again* — that filtering was
actively hiding ~75-80% of the correct answers. Removing it, and
instead prioritizing a user's own repeat purchases, changed the
result completely (see below). This is a useful case study in why the
evaluation design has to match the actual task definition, not a
generic CF convention.

## Evaluation Results

Evaluated on 4,383 users with held-out purchase history, using a
time-aware train/test split (no data leakage — the model never sees
test-period orders):

| Model                          | Precision@5 | Recall@5 |
|---------------------------------|:-----------:|:--------:|
| Most Popular Products (baseline)| 0.117       | 0.047    |
| User-Based Collaborative Filtering | **0.366** | **0.218** |

**The CF model beats the popularity baseline by ~211% on Precision@5.**
In practical terms: on average, roughly 1.8 of the top 5 recommended
products are ones the user actually reorders in the following period,
versus 0.6 for just recommending whatever's popular store-wide.

## Identified Gap / Limitations

- No **item-based CF** or **matrix factorization (e.g. SVD/ALS)**
  comparison yet — user-based CF is O(users²) in similarity computation
  and doesn't scale as well as item-based approaches for large catalogs.
- No **explainability** layer (e.g., "recommended because users similar
  to you also bought X").
- Uses only the binary `reordered` signal — ignores cart position,
  time-of-day, day-of-week, and days-since-prior-order, which are all
  present in the dataset and likely predictive.
- Cold-start handling is a flat popularity fallback; no content-based
  fallback using aisle/department metadata.

These are natural next steps for extending this into a full research
project (matches Step 9 of the project plan: advanced features).

## Setup

```bash
pip install -r requirements.txt
```

## Running

From the `Notebooks/` directory:

```bash
# EDA + baseline recommendations
python Recommendation_System.py

# Evaluation (Precision@K, Recall@K vs. baseline)
python Evaluate_Recommender.py
```

## Technologies Used

- Python, Pandas, NumPy, SciPy (sparse matrices)
- Scikit-learn (cosine similarity)
- Matplotlib (visualization)

## Output

- Top 5 product recommendations per user
- Top 10 most purchased products graph (`Outputs/top_10_products.png`)
- Precision@5 / Recall@5 vs. popularity baseline
