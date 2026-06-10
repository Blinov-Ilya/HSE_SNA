# HSE SNA — Graph-Based Recommender System

Course project on social network analysis and graph machine learning.  
Goal: predict the **next product** a user will view, add to cart, or order.

We build **bipartite graphs** (sessions/orders/customers ↔ products) and compare several approaches:
- simple baselines (Popularity, ItemKNN)
- **LightGCN** — a lightweight graph model for recommendations
- **customer-item LightGCN** — the same idea, but with customer histories instead of session/order nodes
- **score fusion** — combines session-item and customer-item LightGCN scores
- **GraphSAGE** (DGL) — a graph neural network with structural features and hard negatives

---

## Task

Each session, order, or customer history has:
- `input_items` — products the user has already interacted with
- `target_item` — the next product to predict

At test time the model ranks **1 correct target + 50 random negatives**.  
Metrics: **Recall@K** (is the target in the top-K?) and **NDCG@K** (how high is the rank?).

For customer-item LightGCN, repeated customer-product interactions are kept as **edge weights**. A customer who interacted with the same product multiple times gets a stronger edge to that product.

---

## Dataset

All experiments use the public Kaggle dataset:

**wafaaelhusseini/e-commerce-transactions-clickstream**

It contains clickstream events (page views, add-to-cart, purchases) with session and product information.

---

## Three Interaction Types

| Type | Meaning | Train graph size |
|------|---------|------------------|
| **page_views** | product page views | ~85k nodes, ~334k edges |
| **add_to_cart** | add-to-cart events | smaller, sparser |
| **orders** | actual orders | ~14k nodes, ~20k edges |

Each type gets its own graph, notebooks, and results folder. The LightGCN experiments are run in two graph formats:

| Format | Graph |
|--------|-------|
| **session-item / order-item** | each session or order is connected to products in its input history |
| **customer-item** | each customer is connected to products from their full history, with repeated edges weighted by counts |

---

## Models

| Model | Idea |
|-------|------|
| **Popularity** | recommend the most popular products |
| **ItemKNN** | items that co-occur with the user's history |
| **LightGCN** | embeddings + linear propagation on the graph, BPR loss |
| **LightGCN score fusion** | freeze session-item and customer-item embeddings, normalize scores, tune a weighted sum, then train a small linear fusion layer |
| **GraphSAGE** | DGL, 2 layers, PageRank/betweenness/k-core as node features, PPR hard negatives, BPR loss |

All graph models are trained on the same splits and evaluated the same way.

---

## Main Results (test)

| Dataset | Best NDCG@10 | Recall@10 | Popularity | ItemKNN | LightGCN | GraphSAGE |
|---------|:------------:|:---------:|:----------:|:-------:|:--------:|:---------:|
| **page_views** | LightGCN **0.239** | 0.459 | 0.129 | 0.229 | **0.239** | 0.119 |
| **add_to_cart** | Popularity **0.166** | 0.348 | **0.166** | 0.163 | 0.109 | 0.160 |
| **orders** | Popularity **0.164** | 0.347 | **0.164** | 0.162 | 0.107 | 0.155 |

*Full metrics (Precision, MRR, @5/@10/@20) are in `results/<dataset>/comparison.csv`.*

## Customer-Item LightGCN Results (test)

These notebooks train LightGCN on customer-product graphs instead of session/order-product graphs.

| Dataset | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---------|:-------:|:---------:|:-------:|:---------:|
| **page_views** | 0.145 | 0.294 | 0.206 | 0.537 |
| **add_to_cart** | 0.130 | 0.279 | 0.190 | 0.522 |
| **orders** | 0.109 | 0.228 | 0.157 | 0.419 |

These results live in:

```
results/user_page_views/
results/user_add_to_cart/
results/user_orders/
```

## Score Fusion Results (test)

The fusion notebook freezes trained LightGCN embeddings and compares:

| Model | Score |
|-------|-------|
| **Session-only** | session/order LightGCN score |
| **User-only** | customer LightGCN score |
| **Manual fusion** | `0.7 * session_score + 0.3 * user_score` |
| **Tuned fusion** | best alpha from validation |
| **Learned fusion** | small linear layer trained with BPR-style loss |

| Dataset | Best fusion | Alpha | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---------|-------------|:-----:|:-------:|:---------:|:-------:|:---------:|
| **page_views** | Learned fusion | 0.7 | 0.243 | 0.463 | 0.291 | 0.654 |
| **orders** | Manual fusion | 0.7 | 0.107 | 0.223 | 0.151 | 0.397 |

For page views, fusion improves over session-only LightGCN. For orders, the gain is very small, so the simpler session/order model is still competitive.

Fusion outputs are saved in:

```
results/fusion/fusion_summary.csv
results/fusion/fusion_alpha_grid.csv
results/fusion/fusion_weights.csv
```

### Key Takeaways

1. **Page views** — **LightGCN** wins. The graph is large; simple propagation scales better than GraphSAGE.
2. **Cart / orders** — **GraphSAGE** beats LightGCN, but **ItemKNN and Popularity** remain strong. Graph models do not always outperform simple baselines.
3. **Customer-item graphs add a second signal** — they are weaker alone for page views, but useful when fused with session intent.
4. **Fusion helps mainly for page views** — current-session behavior should dominate, but customer history can slightly improve ranking.
5. **No single "best" GNN** — results depend on the interaction type and graph size.

---

## Project Layout

```
HSE_SNA/
├── data/
│   ├── init/                  # raw data (events, products, orders, …)
│   ├── processed_*/           # ready-to-train session/order sequences
│   └── processed_user_*/      # ready-to-train customer sequences
├── training/
│   ├── lightgcn_*.ipynb       # LightGCN training notebooks (per interaction type)
│   ├── lightgcn_preprocessing_*.ipynb
│   ├── lightgcn_user_*.ipynb  # customer-item LightGCN notebooks
│   ├── lightgcn_preprocessing_user_*.ipynb
│   ├── lightgcn_score_fusion.ipynb
│   ├── graphsage_lib.py       # GraphSAGE implementation
│   ├── train_graphsage.py       # training script
│   └── graphsage_results.ipynb  # results viewer (no retraining)
├── results/
│   ├── page_views/
│   ├── add_to_cart/
│   ├── orders/
│   ├── user_page_views/
│   ├── user_add_to_cart/
│   ├── user_orders/
│   └── fusion/                # score fusion summaries and alpha grid
├── eda.ipynb                  # exploratory analysis
├── loader.ipynb
└── requirements.txt
```

---

## Quick Start

### 1. Environment

Requires Python 3.11+ and [uv](https://github.com/astral-sh/uv):

```bash
cd HSE_SNA
uv sync
```

For Jupyter, select kernel **HSE SNA (.venv)**:

```bash
.venv/bin/python -m ipykernel install --user --name=hse-sna --display-name="HSE SNA (.venv)"
```

### 2. View Results (already trained)

Open and run:

```
training/graphsage_results.ipynb
```

The notebook only reads existing CSVs from `results/` — **no retraining needed**.

For LightGCN fusion results, open:

```
training/lightgcn_score_fusion.ipynb
```

### 3. Retrain GraphSAGE (optional)

```bash
uv run python training/train_graphsage.py --dataset page_views
uv run python training/train_graphsage.py --dataset all
```

LightGCN training lives in `training/lightgcn_*.ipynb` and `training/lightgcn_user_*.ipynb`.

---

## Where Results Live

| File | Content |
|------|---------|
| `results/<dataset>/comparison.csv` | all models, val + test |
| `results/<dataset>/metrics.csv` | LightGCN metrics |
| `results/<dataset>/graphsage_metrics.csv` | GraphSAGE metrics |
| `results/<dataset>/graphsage_training_history.csv` | loss and val metrics per epoch |
| `results/<dataset>/graph_stats.json` | graph size stats |
| `results/user_<dataset>/metrics.csv` | customer-item LightGCN metrics |
| `results/fusion/fusion_summary.csv` | session-only, user-only, manual fusion, tuned fusion, learned fusion |
| `results/fusion/fusion_alpha_grid.csv` | validation metrics for alpha tuning |
| `results/fusion/fusion_weights.csv` | learned linear fusion weights |

---

## Dependencies

- `torch`, `dgl==1.1.3`, `networkx`, `pandas`, `matplotlib`

On macOS use `dgl==1.1.3` — newer DGL releases often require a graphbolt binary that matches your PyTorch version.
