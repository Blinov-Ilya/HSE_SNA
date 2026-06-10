from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "training"))

from graphsage_lib import DATASETS, train_graphsage


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GraphSAGE recommender with DGL")
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()) + ["all"],
        default="all",
        help="Which interaction dataset to train on",
    )
    args = parser.parse_args()

    datasets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for dataset_name in datasets:
        print(f"\n=== Training GraphSAGE on {dataset_name} ===")
        metrics = train_graphsage(dataset_name, project_root=PROJECT_ROOT)
        print(metrics[["model", "split", "Recall@10", "NDCG@10"]].to_string(index=False))


if __name__ == "__main__":
    main()
