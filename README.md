# HSE SNA — Graph-Based Recommender System

Course project on social network analysis and graph machine learning.  
Goal: predict the **next product** a user will view, add to cart, or order.

We build **bipartite graphs** (sessions/orders ↔ products) and compare several approaches:
- simple baselines (Popularity, ItemKNN)
- **LightGCN** — a lightweight graph model for recommendations
- **GraphSAGE** (DGL) — a graph neural network with structural features and hard negatives

---

## Task

Each session (or order) has:
- `input_items` — products the user has already interacted with
- `target_item` — the next product to predict

At test time the model ranks **1 correct target + 50 random negatives**.  
Metrics: **Recall@K** (is the target in the top-K?) and **NDCG@K** (how high is the rank?).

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

Each type gets its own graph, notebooks, and results folder.

---

## Models

| Model | Idea |
|-------|------|
| **Popularity** | recommend the most popular products |
| **ItemKNN** | items that co-occur with the user's history |
| **LightGCN** | embeddings + linear propagation on the graph, BPR loss |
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

### Key Takeaways

1. **Page views** — **LightGCN** wins. The graph is large; simple propagation scales better than GraphSAGE.
2. **Cart / orders** — **GraphSAGE** beats LightGCN, but **ItemKNN and Popularity** remain strong. Graph models do not always outperform simple baselines.
3. **No single "best" GNN** — results depend on the interaction type and graph size.

---

## Project Layout

```
HSE_SNA/
├── data/
│   ├── init/                  # raw data (events, products, orders, …)
│   └── processed_*/           # ready-to-train sequences
├── training/
│   ├── lightgcn_*.ipynb       # LightGCN training notebooks (per interaction type)
│   ├── lightgcn_preprocessing_*.ipynb
│   ├── graphsage_lib.py       # GraphSAGE implementation
│   ├── train_graphsage.py       # training script
│   └── graphsage_results.ipynb  # results viewer (no retraining)
├── results/
│   ├── page_views/
│   ├── add_to_cart/
│   └── orders/                # comparison.csv, metrics, models, plots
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

### 3. Retrain GraphSAGE (optional)

```bash
uv run python training/train_graphsage.py --dataset page_views
uv run python training/train_graphsage.py --dataset all
```

LightGCN training lives in `training/lightgcn_*.ipynb`.

---

## Where Results Live

| File | Content |
|------|---------|
| `results/<dataset>/comparison.csv` | all models, val + test |
| `results/<dataset>/metrics.csv` | LightGCN metrics |
| `results/<dataset>/graphsage_metrics.csv` | GraphSAGE metrics |
| `results/<dataset>/graphsage_training_history.csv` | loss and val metrics per epoch |
| `results/<dataset>/graph_stats.json` | graph size stats |

---

## Dependencies

- `torch`, `dgl==1.1.3`, `networkx`, `pandas`, `matplotlib`

On macOS use `dgl==1.1.3` — newer DGL releases often require a graphbolt binary that matches your PyTorch version.
