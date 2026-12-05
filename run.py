"""Fine-tune and evaluate BERTweet / Chinese BERT on deduplicated CSS datasets.

This script reproduces the deduplication experiments from:
"Enhancing Data Quality through Simple De-duplication: Navigating Responsible
Computational Social Science Research" (Mu et al., EMNLP 2024).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from simpletransformers.classification import ClassificationModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

DEFAULT_SEEDS = (443, 4396, 2200)
CHINESE_DATASETS = {"stannker", "wb16"}


@dataclass(frozen=True)
class ModelConfig:
    """Model architecture and sequence length configuration."""

    model_type: str
    model_name: str
    max_seq_length: int


TWITTER_CONFIG = ModelConfig(
    model_type="bertweet",
    model_name="vinai/bertweet-base",
    max_seq_length=128,
)

WEIBO_CONFIG = ModelConfig(
    model_type="bert",
    model_name="bert-base-chinese",
    max_seq_length=256,
)


def get_model_config(file_path: Path) -> ModelConfig:
    """Select the appropriate backbone model based on dataset language."""
    stem = file_path.stem.lower()
    if "weibo" in stem or stem in CHINESE_DATASETS:
        return WEIBO_CONFIG
    return TWITTER_CONFIG


def build_train_args(
    config: ModelConfig,
    output_dir: Path,
    seed: int,
) -> dict[str, object]:
    """Construct training arguments for simpletransformers ClassificationModel."""
    best_model_dir = output_dir / "bestmodel"
    return {
        "sliding_window": False,
        "output_dir": str(output_dir),
        "best_model_dir": str(best_model_dir),
        "manual_seed": seed,
        "save_model_every_epoch": False,
        "use_early_stopping": True,
        "evaluate_during_training": True,
        "early_stopping_metric": "eval_loss",
        "reprocess_input_data": True,
        "overwrite_output_dir": True,
        "early_stopping_patience": 2,
        "evaluate_during_training_steps": -1,
        "use_cached_eval_features": False,
        "max_seq_length": config.max_seq_length,
        "learning_rate": 2e-5,
        "num_train_epochs": 5,
        "do_lower_case": True,
        "train_batch_size": 64,
        "eval_batch_size": 64,
        "save_steps": -1,
        "regression": False,
        "silent": True,
        "use_multiprocessing": False,
        "use_multiprocessing_for_evaluation": False,
        "process_count": 1,
    }


def split_and_deduplicate(
    data: pd.DataFrame,
    deduplicate: bool = True,
    split_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 70/10/20 train/dev/test splits and remove train-test duplicates."""
    df = pd.DataFrame({"text": data["clean"], "labels": data["labels"]})

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=split_seed,
        stratify=df["labels"],
    )
    train_df, dev_df = train_test_split(
        train_df,
        test_size=0.125,
        random_state=split_seed,
        stratify=train_df["labels"],
    )

    original_train_size = len(train_df)
    if deduplicate:
        is_duplicate = train_df["text"].isin(test_df["text"])
        train_df = train_df.loc[~is_duplicate].reset_index(drop=True)

    print(
        f"Split sizes -> train: {len(train_df)} "
        f"(before dedup: {original_train_size}), "
        f"dev: {len(dev_df)}, test: {len(test_df)}"
    )
    return train_df, dev_df.reset_index(drop=True), test_df.reset_index(drop=True)


def run_experiment(
    data: pd.DataFrame,
    config: ModelConfig,
    output_dir: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    deduplicate: bool = True,
    use_cuda: bool = True,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Train and evaluate a classifier across multiple random seeds."""
    train_df, dev_df, test_df = split_and_deduplicate(data, deduplicate=deduplicate)
    num_labels = data["labels"].nunique()

    f1_scores: list[float] = []
    acc_scores: list[float] = []

    for seed in seeds:
        train_args = build_train_args(config=config, output_dir=output_dir, seed=seed)
        model = ClassificationModel(
            config.model_type,
            config.model_name,
            args=train_args,
            num_labels=num_labels,
            use_cuda=use_cuda,
        )
        model.train_model(train_df, eval_df=dev_df)

        best_model = ClassificationModel(
            config.model_type,
            str(output_dir / "bestmodel"),
            args=train_args,
            use_cuda=use_cuda,
        )
        predictions, _ = best_model.predict(test_df["text"].tolist())

        macro_f1 = precision_recall_fscore_support(
            test_df["labels"].values,
            predictions,
            average="macro",
        )[2]
        acc = accuracy_score(test_df["labels"].values, predictions)

        f1_scores.append(float(macro_f1))
        acc_scores.append(float(acc))

    f1_summary = (round(float(np.mean(f1_scores)), 3), round(float(np.std(f1_scores)), 3))
    acc_summary = (round(float(np.mean(acc_scores)), 3), round(float(np.std(acc_scores)), 3))

    print(f"Per-seed Macro-F1 : {[round(x, 4) for x in f1_scores]}")
    print(f"Per-seed Accuracy : {[round(x, 4) for x in acc_scores]}")
    return f1_summary, acc_summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run CSS dataset de-duplication classification experiments."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("all_dataset"),
        help="Directory containing dataset CSV files (default: all_dataset).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional single CSV filename (e.g., bragging.csv) to evaluate.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/final_dupli"),
        help="Directory to save model outputs (default: outputs/final_dupli).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds for repeated runs (default: 443 4396 2200).",
    )
    parser.add_argument(
        "--no_dedup",
        action="store_true",
        help="Disable train-test duplicate removal (evaluate on raw splits).",
    )
    parser.add_argument(
        "--no_cuda",
        action="store_true",
        help="Run on CPU instead of GPU.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for running experiments over one or all CSV datasets."""
    args = parse_args()

    if args.dataset:
        target = args.data_dir / args.dataset
        if not target.exists():
            raise FileNotFoundError(f"Dataset not found: {target}")
        csv_files = [target]
    else:
        csv_files = sorted(args.data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {args.data_dir}")

    for file_path in csv_files:
        config = get_model_config(file_path)
        print(f"=== Dataset: {file_path.name} ({config.model_name}) ===")
        data = pd.read_csv(file_path)
        f1_summary, acc_summary = run_experiment(
            data=data,
            config=config,
            output_dir=args.output_dir,
            seeds=args.seeds,
            deduplicate=not args.no_dedup,
            use_cuda=not args.no_cuda,
        )
        print(f"Macro-F1 (mean, std): {f1_summary}")
        print(f"Accuracy (mean, std): {acc_summary}\n")


if __name__ == "__main__":
    main()
