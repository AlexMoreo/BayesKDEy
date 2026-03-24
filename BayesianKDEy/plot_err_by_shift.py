import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from BayesianKDEy.datasets import (
    CIFAR100Handler,
    LeQuaHandler,
    UCIMulticlassHandler,
    VisualDataHandler,
)


DATASET_HANDLERS = (
    UCIMulticlassHandler,
    VisualDataHandler,
    CIFAR100Handler,
    LeQuaHandler,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot absolute error as a function of the distribution shift for a "
            "specific dataset and one or more methods."
        )
    )
    parser.add_argument("dataset", help="Dataset name, e.g. mnist-l or LeQua2024-T2")
    parser.add_argument(
        "methods",
        nargs="+",
        help="One or more method names, e.g. KDEyML ACC",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Base directory containing the evaluation results",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Number of shift bins to aggregate before plotting",
    )
    parser.add_argument(
        "--x-axis",
        choices=("error", "vertex"),
        default="error",
        help="Quantity to use on the x-axis: distribution shift or distance to closest vertex",
    )
    return parser.parse_args()


def infer_modality(dataset_name: str) -> str:
    matches = [
        handler.data_modality()
        for handler in DATASET_HANDLERS
        if dataset_name in handler.get_datasets()
    ]

    if not matches:
        known_datasets = sorted(
            {
                dataset
                for handler in DATASET_HANDLERS
                for dataset in handler.get_datasets()
            }
        )
        raise ValueError(
            f"Unknown dataset {dataset_name!r}. Known datasets are: {', '.join(known_datasets)}"
        )

    if len(set(matches)) > 1:
        raise ValueError(
            f"Dataset {dataset_name!r} matches multiple modalities: {sorted(set(matches))}"
        )

    return matches[0]


def get_result_path(results_dir: Path, dataset_name: str, method_name: str) -> Path:
    modality = infer_modality(dataset_name)
    return results_dir / "evaluation" / modality / f"{dataset_name}__{method_name}.pkl"


def load_plot_data(result_path: Path, x_axis: str):
    if not result_path.exists():
        raise FileNotFoundError(f"Result file not found: {result_path}")

    with result_path.open("rb") as fin:
        report = pickle.load(fin)

    if "results" not in report:
        raise KeyError(f"Missing 'results' in pickle file: {result_path}")

    results = report["results"]
    for column in ("ae",):
        if column not in results:
            raise KeyError(f"Missing column {column!r} in {result_path}")

    abs_error = np.asarray(results["ae"], dtype=float)
    if x_axis == "error":
        if "shift" not in results:
            raise KeyError(f"Missing column 'shift' in {result_path}")
        x_values = np.asarray(results["shift"], dtype=float)
    else:
        if "true-prevs" not in results:
            raise KeyError(f"Missing column 'true-prevs' in {result_path}")
        true_prevs = np.asarray(results["true-prevs"], dtype=float)
        x_values = 1.0 - np.max(true_prevs, axis=1)

    if x_values.shape != abs_error.shape:
        raise ValueError(
            f"Incompatible shapes for x-axis values and 'ae': {x_values.shape} vs {abs_error.shape}"
        )

    order = np.argsort(x_values)
    return x_values[order], abs_error[order]


def bin_by_shift(x_values: np.ndarray, abs_error: np.ndarray, n_bins: int):
    if n_bins <= 0:
        raise ValueError(f"Number of bins must be positive, got {n_bins}")

    if len(x_values) == 0:
        raise ValueError("No samples available for plotting")

    if np.allclose(x_values, x_values[0]):
        return np.asarray([x_values[0]]), np.asarray([abs_error.mean()]), np.asarray([abs_error.std()])

    bin_edges = np.linspace(x_values.min(), x_values.max(), n_bins + 1)
    bin_ids = np.digitize(x_values, bin_edges[1:-1], right=False)

    bin_centers = []
    bin_means = []
    bin_errors = []

    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not np.any(mask):
            continue

        x_values_in_bin = x_values[mask]
        err_in_bin = abs_error[mask]

        bin_centers.append(x_values_in_bin.mean())
        bin_means.append(err_in_bin.mean())
        bin_errors.append(err_in_bin.std())

    return np.asarray(bin_centers), np.asarray(bin_means), np.asarray(bin_errors)


def main():
    args = parse_args()
    output_name = "__".join(args.methods)
    output_path = Path("figures") / f"{args.dataset}_{output_name}_{args.x_axis}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8*2, 5*2))
    for method in args.methods:
        result_path = get_result_path(args.results_dir, args.dataset, method)
        x_values, abs_error = load_plot_data(result_path, args.x_axis)
        binned_shift, binned_error, binned_std = bin_by_shift(x_values, abs_error, args.bins)
        plt.errorbar(
            binned_shift,
            binned_error,
            yerr=binned_std,
            fmt="-o",
            linewidth=1.5,
            capsize=4,
            markersize=5,
            label=method,
        )

    plt.xlabel("Shift" if args.x_axis == "error" else "Distance to closest vertex")
    plt.ylabel("Absolute error")
    plt.title(args.dataset)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
