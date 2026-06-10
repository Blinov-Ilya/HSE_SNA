"""GraphSAGE recommendation pipeline with DGL, NetworkX structural features, and PPR hard negatives."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import random
from pathlib import Path
import time
import dgl
import dgl.function as fn
import networkx as nx
import numpy as np
import pandas as pd
import torch
from dgl.nn import SAGEConv
from torch import nn
from torch.nn import functional as F


@dataclass
class DatasetSpec:
    name: str
    data_dir: Path
    sequence_file: str
    time_col: str
    entity_col: str
    entity_label: str


DATASETS = {
    "page_views": DatasetSpec(
        name="page_views",
        data_dir=Path("data/processed_page_views"),
        sequence_file="page_view_sequences.csv",
        time_col="last_time",
        entity_col="session_id",
        entity_label="session",
    ),
    "add_to_cart": DatasetSpec(
        name="add_to_cart",
        data_dir=Path("data/processed_add_to_cart"),
        sequence_file="click_sequences.csv",
        time_col="last_time",
        entity_col="session_id",
        entity_label="session",
    ),
    "orders": DatasetSpec(
        name="orders",
        data_dir=Path("data/processed_orders"),
        sequence_file="order_sequences.csv",
        time_col="order_time",
        entity_col="order_id",
        entity_label="order",
    ),
}


DEFAULT_CONFIG = {
    "seed": 42,
    "val_frac": 0.10,
    "test_frac": 0.10,
    "negatives": 50,
    "epochs": 10,
    "batch_size": 4096,
    "lr": 0.001,
    "weight_decay": 1e-6,
    "hidden_dim": 64,
    "num_layers": 2,
    "dropout": 0.5,
    "train_negatives": 5,
    "ppr_top_k": 100,
    "ppr_alpha": 0.85,
    "patience": 4,
}


class ConcatMeanSAGEConv(nn.Module):
    """Mean neighbor aggregation with concat(self, mean(neighbors)) before linear update.

    DGL's ``SAGEConv`` with ``aggregator_type='mean'`` applies separate linear maps to
    self and neighbor features and sums them. The lecture variant concatenates the node
    vector with the mean-pooled neighbor vector before a single linear update. We reuse
    the same mean message passing primitive as ``SAGEConv``.
    """

    def __init__(self, in_feats: int, out_feats: int, feat_drop: float = 0.0):
        super().__init__()
        self.sage = SAGEConv(
            in_feats,
            in_feats,
            aggregator_type="mean",
            feat_drop=feat_drop,
            bias=False,
        )
        self.fc = nn.Linear(in_feats * 2, out_feats)

    def forward(self, graph: dgl.DGLGraph, feat: torch.Tensor) -> torch.Tensor:
        feat = self.sage.feat_drop(feat)
        graph = graph.local_var()
        graph.ndata["h"] = feat
        # Mean aggregation as in dgl.nn.SAGEConv(aggregator_type='mean'), then lecture-style concat.
        graph.update_all(fn.copy_u("h", "m"), fn.mean("m", "neigh"))
        neigh = graph.ndata["neigh"]
        concat = torch.cat([feat, neigh], dim=1)
        return self.fc(concat)


class GraphSAGERecommender(nn.Module):
    def __init__(
        self,
        in_feats: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        layers = []
        in_dim = in_feats
        for layer_idx in range(num_layers):
            out_dim = hidden_dim
            layers.append(ConcatMeanSAGEConv(in_dim, out_dim, feat_drop=dropout if layer_idx == 0 else 0.0))
            in_dim = out_dim
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: dgl.DGLGraph, features: torch.Tensor) -> torch.Tensor:
        h = features
        for layer_idx, layer in enumerate(self.layers):
            h = layer(graph, h)
            if layer_idx < len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)
        return h

    def propagate(self, graph: dgl.DGLGraph, features: torch.Tensor) -> torch.Tensor:
        return self.forward(graph, features)

    def bpr_loss(
        self,
        entity_emb: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
    ) -> torch.Tensor:
        pos_score = (entity_emb * pos_emb).sum(dim=1, keepdim=True)
        neg_score = (entity_emb[:, None, :] * neg_emb).sum(dim=2)
        return -F.logsigmoid(pos_score - neg_score).mean()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(spec: DatasetSpec, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[int], dict[int, int], dict[int, int]]:
    sequences = pd.read_csv(spec.data_dir / spec.sequence_file)
    products = pd.read_csv(spec.data_dir / "products.csv")

    sequences[spec.time_col] = pd.to_datetime(sequences[spec.time_col])
    sequences["input_items"] = sequences["input_items"].map(lambda x: [int(i) for i in x.split()])
    sequences["target_item"] = sequences["target_item"].astype(int)
    products["product_id"] = products["product_id"].astype(int)

    n = len(sequences)
    test_start = int(n * (1 - config["test_frac"]))
    val_start = int(n * (1 - config["test_frac"] - config["val_frac"]))

    train_df = sequences.iloc[:val_start].reset_index(drop=True)
    val_df = sequences.iloc[val_start:test_start].reset_index(drop=True)
    test_df = sequences.iloc[test_start:].reset_index(drop=True)

    all_items = sorted(products["product_id"].unique().tolist())
    item_to_node = {item: idx for idx, item in enumerate(all_items)}
    node_to_item = {idx: item for item, idx in item_to_node.items()}
    return train_df, val_df, test_df, all_items, item_to_node, node_to_item


def build_bipartite_graph(
    train_df: pd.DataFrame,
    item_to_node: dict[int, int],
    all_items: list[int],
    entity_label: str = "session",
) -> tuple[dgl.DGLGraph, np.ndarray, dict[int, set[int]], dict]:
    n_items = len(all_items)
    edge_weight: dict[tuple[int, int], float] = {}
    seen_items: dict[int, set[int]] = defaultdict(set)

    for row_id, row in enumerate(train_df.itertuples(index=False)):
        entity_node = n_items + row_id
        counts = Counter(row.input_items)
        for item, count in counts.items():
            item_node = item_to_node[item]
            edge_weight[(entity_node, item_node)] = float(count)
            seen_items[entity_node].add(item_node)

    src, dst = [], []
    for entity_node, item_node in edge_weight:
        src.extend([entity_node, item_node])
        dst.extend([item_node, entity_node])

    n_nodes = n_items + len(train_df)
    graph = dgl.graph((src, dst), num_nodes=n_nodes)
    graph = dgl.add_reverse_edges(graph, copy_edata=False)
    graph = dgl.add_self_loop(graph)

    pairs = np.array(list(edge_weight.keys()), dtype=np.int64)
    degree = np.zeros(n_nodes, dtype=np.float32)
    for node in src:
        degree[node] += 1.0

    stats = {
        "nodes": n_nodes,
        "product_nodes": n_items,
        f"{entity_label}_nodes": len(train_df),
        "edges": len(edge_weight),
        "dgl_edges": int(graph.num_edges()),
        "isolated_products": int((degree[:n_items] == 0).sum()),
    }
    return graph, pairs, seen_items, stats


def _normalize(values: np.ndarray) -> np.ndarray:
    vmin = float(values.min())
    vmax = float(values.max())
    if math.isclose(vmin, vmax):
        return np.zeros_like(values, dtype=np.float32)
    return ((values - vmin) / (vmax - vmin)).astype(np.float32)


def compute_structural_features(
    graph: dgl.DGLGraph,
    n_items: int,
    train_df: pd.DataFrame,
    item_to_node: dict[int, int],
) -> np.ndarray:
    """Compute PageRank, betweenness centrality, and k-core levels with NetworkX."""
    src, dst = graph.edges()
    src = src.numpy()
    dst = dst.numpy()

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(graph.num_nodes()))
    for u, v in zip(src, dst):
        if u != v:
            nx_graph.add_edge(int(u), int(v))

    pagerank = nx.pagerank(nx_graph, alpha=0.85)
    core_numbers = nx.core_number(nx_graph)

    item_graph = nx.Graph()
    item_graph.add_nodes_from(range(n_items))
    for row in train_df.itertuples(index=False):
        item_nodes = [item_to_node[item] for item in row.input_items]
        for i in range(len(item_nodes)):
            for j in range(i + 1, len(item_nodes)):
                a, b = item_nodes[i], item_nodes[j]
                if item_graph.has_edge(a, b):
                    item_graph[a][b]["weight"] += 1.0
                else:
                    item_graph.add_edge(a, b, weight=1.0)

    item_betweenness = nx.betweenness_centrality(item_graph, weight="weight", normalized=True)

    n_nodes = graph.num_nodes()
    pagerank_arr = np.array([pagerank.get(i, 0.0) for i in range(n_nodes)], dtype=np.float32)
    core_arr = np.array([core_numbers.get(i, 0) for i in range(n_nodes)], dtype=np.float32)
    betweenness_arr = np.zeros(n_nodes, dtype=np.float32)
    for item_node, value in item_betweenness.items():
        betweenness_arr[item_node] = value

    for row_id, row in enumerate(train_df.itertuples(index=False)):
        entity_node = n_items + row_id
        item_nodes = [item_to_node[item] for item in row.input_items]
        if item_nodes:
            betweenness_arr[entity_node] = float(np.mean([betweenness_arr[node] for node in item_nodes]))

    features = np.column_stack(
        [
            _normalize(pagerank_arr),
            _normalize(betweenness_arr),
            _normalize(core_arr),
            np.concatenate([np.ones(n_items, dtype=np.float32), np.zeros(n_nodes - n_items, dtype=np.float32)]),
            np.concatenate([np.zeros(n_items, dtype=np.float32), np.ones(n_nodes - n_items, dtype=np.float32)]),
        ]
    )
    return features.astype(np.float32)


def build_item_ppr_neighbors(
    train_df: pd.DataFrame,
    item_to_node: dict[int, int],
    n_items: int,
    top_k: int,
    alpha: float,
    graph_top_k: int = 50,
) -> dict[int, list[int]]:
    """Personalized PageRank hard-negative candidates on a sparsified item graph."""
    cooc: dict[int, Counter] = defaultdict(Counter)
    for row in train_df.itertuples(index=False):
        item_nodes = [item_to_node[item] for item in row.input_items]
        for i in range(len(item_nodes)):
            for j in range(i + 1, len(item_nodes)):
                a, b = item_nodes[i], item_nodes[j]
                cooc[a][b] += 1.0
                cooc[b][a] += 1.0

    item_graph = nx.DiGraph()
    item_graph.add_nodes_from(range(n_items))
    for src, neighbors in cooc.items():
        for dst, weight in neighbors.most_common(graph_top_k):
            item_graph.add_edge(src, dst, weight=weight)

    ppr_neighbors: dict[int, list[int]] = {}
    for item_node in range(n_items):
        if item_graph.out_degree(item_node) == 0:
            ppr_neighbors[item_node] = []
            continue
        personalization = {item_node: 1.0}
        scores = nx.pagerank(
            item_graph,
            alpha=alpha,
            personalization=personalization,
            weight="weight",
            max_iter=30,
            tol=1e-4,
        )
        ranked = sorted(
            ((node, score) for node, score in scores.items() if node != item_node),
            key=lambda x: x[1],
            reverse=True,
        )
        ppr_neighbors[item_node] = [node for node, _ in ranked[:top_k]]
    return ppr_neighbors


def make_eval_negatives(
    frame: pd.DataFrame,
    all_items: list[int],
    n_negatives: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    negatives = []
    for row in frame.itertuples(index=False):
        blocked = set(row.input_items)
        blocked.add(row.target_item)
        picks = []
        while len(picks) < n_negatives:
            item = int(rng.choice(all_items))
            if item not in blocked and item not in picks:
                picks.append(item)
        negatives.append(picks)
    out = frame.copy()
    out["negatives"] = negatives
    return out


def sample_ppr_hard_negatives(
    entity_nodes: np.ndarray,
    pos_items: np.ndarray,
    n_negatives: int,
    seen_items: dict[int, set[int]],
    ppr_neighbors: dict[int, list[int]],
    n_items: int,
    rng: np.random.Generator,
) -> np.ndarray:
    negatives = np.empty((len(entity_nodes), n_negatives), dtype=np.int64)
    for i, (entity_node, pos_item) in enumerate(zip(entity_nodes, pos_items)):
        blocked = seen_items[int(entity_node)]
        candidates = [node for node in ppr_neighbors.get(int(pos_item), []) if node not in blocked]
        for j in range(n_negatives):
            if candidates:
                neg = int(candidates[rng.integers(0, len(candidates))])
                if neg not in blocked:
                    negatives[i, j] = neg
                    continue
            while True:
                neg = int(rng.integers(0, n_items))
                if neg not in blocked:
                    negatives[i, j] = neg
                    break
    return negatives


def metrics_from_ranks(ranks: list[int]) -> dict[str, float]:
    out = {}
    for k in [5, 10, 20]:
        hits = np.array([rank <= k for rank in ranks], dtype=np.float32)
        out[f"Precision@{k}"] = float(hits.mean() / k)
        out[f"Recall@{k}"] = float(hits.mean())
        out[f"NDCG@{k}"] = float(np.mean([(1 / math.log2(rank + 1)) if rank <= k else 0 for rank in ranks]))
        out[f"MRR@{k}"] = float(np.mean([(1 / rank) if rank <= k else 0 for rank in ranks]))
    return out


def score_history(row, product_emb: np.ndarray, item_to_node: dict[int, int]) -> np.ndarray:
    history = row.input_items[-20:]
    nodes = [item_to_node[item] for item in history]
    vectors = product_emb[nodes]
    return 0.5 * vectors.mean(axis=0) + 0.5 * vectors[-1]


def evaluate(
    model: GraphSAGERecommender,
    graph: dgl.DGLGraph,
    features: torch.Tensor,
    frame: pd.DataFrame,
    all_items: list[int],
    item_to_node: dict[int, int],
    device: torch.device,
    save_examples: bool = False,
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    with torch.no_grad():
        emb = model.propagate(graph, features).detach().cpu().numpy()
    product_emb = emb[: len(all_items)]

    ranks = []
    examples = []
    for row in frame.itertuples(index=False):
        candidates = [row.target_item] + row.negatives
        candidate_nodes = [item_to_node[item] for item in candidates]
        query = score_history(row, product_emb, item_to_node)
        scores = product_emb[candidate_nodes] @ query
        order = np.argsort(-scores)
        rank = int(np.where(order == 0)[0][0]) + 1
        ranks.append(rank)

        if save_examples and len(examples) < 200:
            entity_id = None
            for field in ("session_id", "order_id"):
                if hasattr(row, field):
                    entity_id = getattr(row, field)
                    break
            examples.append(
                {
                    "entity_id": entity_id,
                    "input_items": " ".join(map(str, row.input_items)),
                    "target_item": row.target_item,
                    "target_rank": rank,
                    "top_10": " ".join(str(candidates[i]) for i in order[:10]),
                }
            )

    return metrics_from_ranks(ranks), pd.DataFrame(examples)


def train_graphsage(
    dataset_name: str,
    project_root: Path | None = None,
    config: dict | None = None,
) -> pd.DataFrame:
    project_root = project_root or Path(__file__).resolve().parents[1]
    spec = DATASETS[dataset_name]
    config = {**DEFAULT_CONFIG, **(config or {})}
    out_dir = project_root / "results" / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df, all_items, item_to_node, node_to_item = load_dataset(
        DatasetSpec(
            name=spec.name,
            data_dir=project_root / spec.data_dir,
            sequence_file=spec.sequence_file,
            time_col=spec.time_col,
            entity_col=spec.entity_col,
            entity_label=spec.entity_label,
        ),
        config,
    )

    print(f"[{dataset_name}] building DGL graph...")
    graph, pairs, seen_items, graph_stats = build_bipartite_graph(
        train_df, item_to_node, all_items, entity_label=spec.entity_label
    )
    print(f"[{dataset_name}] computing NetworkX structural features...")
    node_features = compute_structural_features(graph, len(all_items), train_df, item_to_node)
    graph = graph.to(device)
    features = torch.tensor(node_features, dtype=torch.float32, device=device)

    print(f"[{dataset_name}] building PPR hard-negative index...")
    ppr_neighbors = build_item_ppr_neighbors(
        train_df,
        item_to_node,
        len(all_items),
        top_k=config["ppr_top_k"],
        alpha=config["ppr_alpha"],
    )

    val_eval = make_eval_negatives(val_df, all_items, config["negatives"], config["seed"] + 10)
    test_eval = make_eval_negatives(test_df, all_items, config["negatives"], config["seed"] + 20)

    with open(out_dir / "graph_stats.json", "w", encoding="utf-8") as f:
        json.dump({**graph_stats, "model": "GraphSAGE", "feature_dim": int(node_features.shape[1])}, f, indent=2)

    model = GraphSAGERecommender(
        in_feats=node_features.shape[1],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    rng = np.random.default_rng(config["seed"] + 1)
    history = []
    best_state = None
    best_epoch = 0
    best_ndcg = -1.0
    wait = 0
    start_time = time.time()

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        emb = model.propagate(graph, features)
        order = rng.permutation(len(pairs))
        total_loss = 0.0
        loss_accum = torch.zeros((), device=device)

        for start in range(0, len(order), config["batch_size"]):
            batch = pairs[order[start : start + config["batch_size"]]]
            entity_nodes = batch[:, 0]
            pos_items = batch[:, 1]
            neg_items = sample_ppr_hard_negatives(
                entity_nodes,
                pos_items,
                config["train_negatives"],
                seen_items,
                ppr_neighbors,
                len(all_items),
                rng,
            )

            entity_nodes_t = torch.tensor(entity_nodes, dtype=torch.long, device=device)
            pos_items_t = torch.tensor(pos_items, dtype=torch.long, device=device)
            neg_items_t = torch.tensor(neg_items, dtype=torch.long, device=device)

            batch_loss = model.bpr_loss(emb[entity_nodes_t], emb[pos_items_t], emb[neg_items_t])
            loss_accum = loss_accum + batch_loss * len(batch)
            total_loss += float(batch_loss.detach().cpu()) * len(batch)

        (loss_accum / len(pairs)).backward()
        optimizer.step()

        val_metrics, _ = evaluate(
            model, graph, features, val_eval, all_items, item_to_node, device
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(pairs),
            "val_precision@10": val_metrics["Precision@10"],
            "val_recall@10": val_metrics["Recall@10"],
            "val_ndcg@10": val_metrics["NDCG@10"],
            "val_mrr@10": val_metrics["MRR@10"],
        }
        history.append(row)

        if row["val_ndcg@10"] > best_ndcg:
            best_ndcg = row["val_ndcg@10"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        print(
            f"[{dataset_name}] epoch={epoch:02d} loss={row['train_loss']:.4f} "
            f"recall@10={row['val_recall@10']:.4f} ndcg@10={row['val_ndcg@10']:.4f}"
        )
        if wait >= config["patience"]:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "graphsage_training_history.csv", index=False)
    torch.save(
        {"config": config, "best_epoch": best_epoch, "model_state": model.state_dict()},
        out_dir / "graphsage_model.pt",
    )

    val_metrics, _ = evaluate(model, graph, features, val_eval, all_items, item_to_node, device)
    test_metrics, ranked_examples = evaluate(
        model, graph, features, test_eval, all_items, item_to_node, device, save_examples=True
    )

    metrics = pd.DataFrame(
        [
            {"model": "GraphSAGE", "split": "val", **val_metrics},
            {"model": "GraphSAGE", "split": "test", **test_metrics},
        ]
    )
    metrics.to_csv(out_dir / "graphsage_metrics.csv", index=False)
    ranked_examples.to_csv(out_dir / "graphsage_ranked_examples.csv", index=False)

    with torch.no_grad():
        emb = model.propagate(graph, features).detach().cpu().numpy()
    embedding_df = pd.DataFrame(emb[: len(all_items)], columns=[f"dim_{i}" for i in range(emb.shape[1])])
    embedding_df.insert(0, "product_id", [node_to_item[i] for i in range(len(all_items))])
    embedding_df.to_csv(out_dir / "graphsage_product_embeddings.csv", index=False)

    update_comparison(out_dir)
    print(f"[{dataset_name}] best epoch: {best_epoch}")
    print(f"[{dataset_name}] minutes: {(time.time() - start_time) / 60:.2f}")
    return metrics


def update_comparison(out_dir: Path) -> pd.DataFrame:
    comparison_path = out_dir / "comparison.csv"
    graphsage_metrics_path = out_dir / "graphsage_metrics.csv"

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        comparison = comparison[comparison["model"] != "GraphSAGE"]
    else:
        comparison = pd.DataFrame()

    graphsage_metrics = pd.read_csv(graphsage_metrics_path)
    comparison = pd.concat([comparison, graphsage_metrics], ignore_index=True)
    comparison.to_csv(comparison_path, index=False)
    return comparison
