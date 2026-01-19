#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DTFH Task T5.3 experiments: imputation and bias correction."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
)
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

DATA_URL = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"


def load_and_preprocess_data(url: str) -> tuple[pd.DataFrame, list[str]]:
    data = pd.read_csv(url)
    categorical_cols = data.select_dtypes(include=["object"]).columns.tolist()
    for col in categorical_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
    return data, categorical_cols


def introduce_missingness(
    df: pd.DataFrame,
    missing_fraction: float = 0.1,
    random_state: int | None = None,
    cols_with_missingness: list[str] | None = None,
) -> pd.DataFrame:
    df_missing = df.copy()
    rng = np.random.default_rng(random_state)
    if cols_with_missingness is None:
        cols_with_missingness = df.columns.tolist()
    mask = rng.random((df.shape[0], len(cols_with_missingness))) < missing_fraction
    df_missing.loc[:, cols_with_missingness] = df_missing.loc[:, cols_with_missingness].mask(mask)
    return df_missing


def impute_with_mean(df: pd.DataFrame) -> pd.DataFrame:
    imputer = SimpleImputer(strategy="mean")
    return pd.DataFrame(imputer.fit_transform(df), columns=df.columns)


def impute_with_median(df: pd.DataFrame) -> pd.DataFrame:
    imputer = SimpleImputer(strategy="median")
    return pd.DataFrame(imputer.fit_transform(df), columns=df.columns)


def impute_with_zero(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna(0)


def impute_with_most_frequent(df: pd.DataFrame) -> pd.DataFrame:
    imputer = SimpleImputer(strategy="most_frequent")
    return pd.DataFrame(imputer.fit_transform(df), columns=df.columns)


def impute_with_knn(df: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    imputer = KNNImputer(n_neighbors=k, weights="uniform")
    return pd.DataFrame(imputer.fit_transform(df), columns=df.columns)


def create_metadata(df: pd.DataFrame, categorical_cols: list[str]) -> SingleTableMetadata:
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)
    for col in categorical_cols:
        metadata.update_column(col, sdtype="categorical")
    return metadata


def generate_synthetic_data(
    df: pd.DataFrame,
    metadata: SingleTableMetadata,
    method: str = "ctgan",
    epochs: int = 30,
) -> pd.DataFrame:
    if method == "ctgan":
        model = CTGANSynthesizer(metadata, epochs=epochs)
    elif method == "tvae":
        model = TVAESynthesizer(metadata, epochs=epochs)
    else:
        raise ValueError(f"Unknown synthetic data generation method '{method}'")

    model.fit(df)
    return model.sample(len(df) * 10)


def impute_with_synthetic_data(
    df_missing: pd.DataFrame,
    categorical_cols: list[str],
    metadata: SingleTableMetadata,
    synthetic_method: str = "ctgan",
    k: int = 1,
) -> pd.DataFrame:
    df_complete = df_missing.dropna()
    if df_complete.empty:
        raise ValueError("No complete rows available for imputation.")

    synthetic_data = generate_synthetic_data(df_complete, metadata, method=synthetic_method)
    synthetic_data = synthetic_data[df_missing.columns]

    df_imputed = df_missing.copy()
    rows_with_missing = df_missing.isnull().any(axis=1)

    for idx in df_missing[rows_with_missing].index:
        row = df_missing.loc[idx]
        available_cols = row.notna()
        missing_cols = row.isna()
        available_columns = available_cols[available_cols].index
        missing_columns = missing_cols[missing_cols].index
        if len(available_columns) == 0:
            continue

        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(synthetic_data.loc[:, available_columns].values)

        row_available = row[available_columns].values.reshape(1, -1)
        _, indices = nn.kneighbors(row_available)
        neighbor_values = synthetic_data.iloc[indices[0]][missing_columns]

        for col in missing_columns:
            if col in categorical_cols:
                mode = neighbor_values[col].mode()
                imputed_value = mode[0] if not mode.empty else neighbor_values[col].iloc[0]
            else:
                imputed_value = neighbor_values[col].mean()
            df_imputed.at[idx, col] = imputed_value

    return df_imputed


def validate_model(df: pd.DataFrame, target_col: str = "target") -> float:
    X = df.drop(target_col, axis=1)
    y = df[target_col].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    clf = RandomForestClassifier(random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return accuracy_score(y_test, y_pred)


def run_imputation_experiments(
    data: pd.DataFrame,
    missing_fractions: list[float],
    imputation_methods: list[str],
    categorical_cols: list[str],
    metadata: SingleTableMetadata,
    target_col: str = "target",
    n_runs: int = 10,
) -> dict[str, list[tuple[float, float]]]:
    results = {method: [] for method in imputation_methods}

    columns_to_nan = data.columns.drop(target_col)
    num_cols_to_nan = int(0.6 * len(columns_to_nan))
    rng = np.random.default_rng(42)
    cols_with_missingness = rng.choice(columns_to_nan, size=num_cols_to_nan, replace=False)

    with tqdm(total=len(missing_fractions) * n_runs, desc="Imputation experiments") as pbar:
        for missing_fraction in missing_fractions:
            method_results: dict[str, list[float]] = {method: [] for method in imputation_methods}
            for run in range(n_runs):
                data_missing = introduce_missingness(
                    data,
                    missing_fraction=missing_fraction,
                    random_state=run,
                    cols_with_missingness=cols_with_missingness.tolist(),
                )
                for method in imputation_methods:
                    try:
                        if method == "mean":
                            data_imputed = impute_with_mean(data_missing)
                        elif method == "median":
                            data_imputed = impute_with_median(data_missing)
                        elif method == "zero":
                            data_imputed = impute_with_zero(data_missing)
                        elif method == "most_frequent":
                            data_imputed = impute_with_most_frequent(data_missing)
                        elif method == "knn":
                            data_imputed = impute_with_knn(data_missing)
                        elif method.startswith("synthetic"):
                            parts = method.split("_")
                            synthetic_method = parts[1] if len(parts) > 1 else "ctgan"
                            k = int(parts[2]) if len(parts) > 2 else 1
                            data_imputed = impute_with_synthetic_data(
                                data_missing,
                                categorical_cols,
                                metadata,
                                synthetic_method=synthetic_method,
                                k=k,
                            )
                        else:
                            raise ValueError(f"Imputation method '{method}' not implemented.")

                        acc = validate_model(data_imputed, target_col=target_col)
                        method_results[method].append(acc)
                    except Exception as exc:
                        print(
                            f"Error with {method} at fraction {missing_fraction}, run {run}: {exc}"
                        )
                        method_results[method].append(np.nan)
                pbar.update(1)

            for method in imputation_methods:
                valid_results = [acc for acc in method_results[method] if not np.isnan(acc)]
                if valid_results:
                    mean_acc = float(np.mean(valid_results))
                    std_err = float(np.std(valid_results) / np.sqrt(len(valid_results)))
                else:
                    mean_acc = np.nan
                    std_err = np.nan
                results[method].append((mean_acc, std_err))

    return results


def plot_imputation_results(
    missing_fractions: list[float],
    results: dict[str, list[tuple[float, float]]],
    output_dir: Path,
) -> None:
    plt.figure(figsize=(14, 8))
    markers = ["o", "s", "^", "D", "v", ">", "<", "p", "*", "h", "+", "x", "d"]
    colors = plt.cm.get_cmap("tab10").colors
    method_list = list(results.keys())
    for idx, method in enumerate(method_list):
        means = [x[0] for x in results[method]]
        std_errs = [x[1] for x in results[method]]
        plt.errorbar(
            missing_fractions,
            means,
            yerr=std_errs,
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            label=method.replace("_", " ").capitalize(),
            capsize=3,
        )
    plt.xlabel("Missing Value Fraction")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy vs Missing Value Fraction")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True)
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "imputation_accuracy.png", dpi=200)
    plt.close()


def generate_results_table(
    missing_fractions: list[float],
    results: dict[str, list[tuple[float, float]]],
) -> pd.DataFrame:
    methods = list(results.keys())
    data = []
    for i, mf in enumerate(missing_fractions):
        row: dict[str, str | float] = {"Missing Fraction": mf}
        for method in methods:
            mean_acc, std_err = results[method][i]
            if not np.isnan(mean_acc) and not np.isnan(std_err):
                row[method] = f"{mean_acc:.3f} ± {std_err:.3f}"
            else:
                row[method] = "N/A"
        data.append(row)
    return pd.DataFrame(data)


def plot_heatmap(df_results: pd.DataFrame, output_dir: Path) -> None:
    df_heatmap = df_results.copy()
    for col in df_heatmap.columns[1:]:
        df_heatmap[col] = df_heatmap[col].str.extract(r"([0-9\.]+)").astype(float)

    df_heatmap.columns = [
        f"SYNTH: {col}" if col.startswith("synthetic") else col for col in df_heatmap.columns
    ]

    plt.figure(figsize=(12, 8))
    sns.heatmap(df_heatmap.set_index("Missing Fraction"), annot=True, cmap="YlGnBu", fmt=".3f")
    plt.xticks(rotation=45, ha="right")
    plt.title("Model Accuracy Heatmap with Highlighted Synthetic Methods")
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "imputation_heatmap.png", dpi=200)
    plt.close()


def validate_model_with_fairness(
    df: pd.DataFrame,
    target_col: str = "target",
    sensitive_feature: str = "sex",
) -> dict[str, float]:
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    A = df[sensitive_feature]
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, stratify=y, random_state=42
    )
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "dpd": demographic_parity_difference(y_test, y_pred, sensitive_features=A_test),
        "eod": equalized_odds_difference(y_test, y_pred, sensitive_features=A_test),
    }


def evaluate_model_fairness_cv(
    df: pd.DataFrame,
    target_col: str,
    sensitive_feature: str,
    model: RandomForestClassifier,
) -> tuple[float, float, float, float, float, float]:
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    A = df[sensitive_feature]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    acc_scores, dpd_scores, eod_scores = [], [], []
    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        A_test = A.iloc[test_index]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc_scores.append(accuracy_score(y_test, y_pred))
        dpd_scores.append(
            demographic_parity_difference(y_test, y_pred, sensitive_features=A_test)
        )
        eod_scores.append(
            equalized_odds_difference(y_test, y_pred, sensitive_features=A_test)
        )

    return (
        float(np.mean(acc_scores)),
        float(np.mean(dpd_scores)),
        float(np.mean(eod_scores)),
        float(np.std(acc_scores)),
        float(np.std(dpd_scores)),
        float(np.std(eod_scores)),
    )


def rebalance_with_synthetic_data(
    df: pd.DataFrame,
    target_col: str,
    sensitive_feature: str,
    ratio: float = 1.0,
    epochs: int = 50,
) -> pd.DataFrame:
    df_minority = df[(df[target_col] == 1) & (df[sensitive_feature] == 1)]
    metadata = create_metadata(df_minority, [])
    model = CTGANSynthesizer(metadata, epochs=epochs)
    model.fit(df_minority)
    synthetic_data = model.sample(int(len(df_minority) * ratio))
    return pd.concat([df, synthetic_data]).sample(frac=1, random_state=42).reset_index(drop=True)


def plot_group_distributions(df: pd.DataFrame, title: str, output_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.countplot(x="target", hue="sex", data=df)
    plt.title(title)
    plt.xlabel("Target")
    plt.ylabel("Count")
    plt.legend(title="Sex", labels=["Female", "Male"])
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_title = title.lower().replace(" ", "_")
    plt.savefig(output_dir / f"{safe_title}.png", dpi=200)
    plt.close()


def plot_fairness_metrics_comparison(
    metrics_before: dict[str, float],
    metrics_after: dict[str, float],
    output_dir: Path,
) -> None:
    metrics_df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Demographic Parity Difference", "Equalized Odds Difference"],
            "Before": [
                metrics_before["accuracy"],
                metrics_before["dpd"],
                metrics_before["eod"],
            ],
            "After": [metrics_after["accuracy"], metrics_after["dpd"], metrics_after["eod"]],
        }
    )

    metrics_df.set_index("Metric").plot(
        kind="bar", figsize=(10, 6), color=["skyblue", "salmon"]
    )
    plt.title("Fairness Metrics Before and After Bias Correction")
    plt.ylabel("Metric Value")
    plt.legend(title="Correction Status")
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "fairness_metrics_comparison.png", dpi=200)
    plt.close()


def run_bias_correction_experiment(output_dir: Path) -> pd.DataFrame:
    data, _ = load_and_preprocess_data(DATA_URL)
    target_col = "target"
    sensitive_feature = "sex"

    metrics_before = validate_model_with_fairness(data, target_col, sensitive_feature)
    plot_group_distributions(data, "Group Distribution Before Bias Correction", output_dir)

    ratios = [0.2, 0.5, 1.0]
    results = {
        "ratio": [],
        "accuracy": [],
        "dpd": [],
        "eod": [],
        "accuracy_std": [],
        "dpd_std": [],
        "eod_std": [],
    }

    for ratio in ratios:
        df_rebalanced = rebalance_with_synthetic_data(
            data, target_col, sensitive_feature, ratio=ratio
        )
        model = RandomForestClassifier(random_state=42)
        acc, dpd, eod, acc_std, dpd_std, eod_std = evaluate_model_fairness_cv(
            df_rebalanced, target_col, sensitive_feature, model
        )
        results["ratio"].append(ratio)
        results["accuracy"].append(acc)
        results["dpd"].append(dpd)
        results["eod"].append(eod)
        results["accuracy_std"].append(acc_std)
        results["dpd_std"].append(dpd_std)
        results["eod_std"].append(eod_std)

    metrics_after = validate_model_with_fairness(
        rebalance_with_synthetic_data(data, target_col, sensitive_feature, ratio=1.0),
        target_col,
        sensitive_feature,
    )
    plot_group_distributions(
        rebalance_with_synthetic_data(data, target_col, sensitive_feature, ratio=1.0),
        "Group Distribution After Bias Correction",
        output_dir,
    )
    plot_fairness_metrics_comparison(metrics_before, metrics_after, output_dir)

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "fairness_metrics.csv", index=False)
    return results_df


def run_imputation_pipeline(output_dir: Path) -> pd.DataFrame:
    data, categorical_cols = load_and_preprocess_data(DATA_URL)
    metadata = create_metadata(data, categorical_cols)
    missing_fractions = np.linspace(0.01, 0.25, 6).tolist()
    imputation_methods = [
        "mean",
        "median",
        "most_frequent",
        "zero",
        "knn",
        "synthetic_ctgan_1",
        "synthetic_ctgan_3",
        "synthetic_ctgan_5",
        "synthetic_tvae_1",
        "synthetic_tvae_3",
        "synthetic_tvae_5",
    ]

    results = run_imputation_experiments(
        data,
        missing_fractions,
        imputation_methods,
        categorical_cols,
        metadata,
        target_col="target",
        n_runs=10,
    )
    plot_imputation_results(missing_fractions, results, output_dir)
    df_results = generate_results_table(missing_fractions, results)
    df_results.to_csv(output_dir / "imputation_results.csv", index=False)
    plot_heatmap(df_results, output_dir)
    return df_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DTFH T5.3: imputation and bias correction experiments."
    )
    parser.add_argument(
        "--task",
        choices=["imputation", "bias", "all"],
        default="all",
        help="Which experiment to run.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to store plots and CSVs.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    if args.task in {"imputation", "all"}:
        run_imputation_pipeline(output_dir)

    if args.task in {"bias", "all"}:
        run_bias_correction_experiment(output_dir)


if __name__ == "__main__":
    main()
