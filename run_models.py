#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate four regression models with repeated 5-fold cross-validation.

The dataset is loaded through the repository's read_data() function. Because
read_data() returns a train/test split, this script recombines both portions to
recover the complete cleaned dataset before making the repeated CV folds.

Example:
    python run_models.py
    python run_models.py --seeds 11,22,33,44,55 --output results/ml_results.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_OUTPUT = ROOT / "results" / "run_models_results.json"


def load_read_data_function(root: Path):
    """Load read_data() from common repository filename variants."""
    candidates = [root / "read_data.py", root / "read_data.py.py"]
    module_path = next((p for p in candidates if p.is_file()), None)
    if module_path is None:
        raise FileNotFoundError(
            "Nao encontrei read_data.py nem read_data.py.py no diretorio: "
            f"{root}. Coloque o leitor de dados junto a run_models.py."
        )
    spec = importlib.util.spec_from_file_location("repository_read_data", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Nao foi possivel carregar o modulo: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "read_data"):
        raise AttributeError(f"O arquivo {module_path.name} nao define read_data().")
    return module.read_data, module_path


def json_safe(value: Any):
    """Convert NumPy/Pandas values and non-finite floats into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate R2, RMSE and MAPE (percentage), robust to zero targets."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    nonzero = np.abs(y_true) > np.finfo(float).eps
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
        if np.any(nonzero)
        else float("nan")
    )
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_percent": mape,
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def build_models(seed: int) -> dict[str, Any]:
    """Build regression estimators; scaling is applied only where appropriate."""
    return {
        "linear_regression": LinearRegression(),
        "knn_regressor": make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")
        ),
        # The target UCS is continuous, therefore SVR (not classification SVC) is used.
        "support_vector_regressor": make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=1.0, epsilon=0.1)
        ),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=300,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Avalia regressao linear, KNN, SVR e Random Forest em validacao "
            "cruzada repetida; salva metricas e previsoes em JSON."
        )
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Cinco ou mais sementes separadas por virgula (padrao: 42,43,44,45,46).",
    )
    parser.add_argument("--folds", type=int, default=5, help="Numero de folds (padrao: 5).")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Caminho do arquivo JSON de resultados.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Caminho do CSV; se omitido, usa o padrao definido por read_data().",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    except ValueError as exc:
        raise SystemExit("Erro: --seeds deve conter inteiros separados por virgula.") from exc
    if not seeds:
        raise SystemExit("Erro: informe ao menos uma semente em --seeds.")
    if args.folds < 2:
        raise SystemExit("Erro: --folds deve ser pelo menos 2.")

    read_data, reader_path = load_read_data_function(ROOT)
    load_kwargs = {"path": str(args.data_path)} if args.data_path is not None else {}
    # Fix the initial split seed; the complete dataset is reconstructed below.
    initial = read_data(random_state=seeds[0], **load_kwargs)
    X = np.concatenate(
        [np.asarray(initial["X_train"]), np.asarray(initial["X_test"])], axis=0
    )
    y = np.concatenate(
        [np.asarray(initial["y_train"]), np.asarray(initial["y_test"])], axis=1
    ).reshape(-1)
    feature_names = [str(name) for name in np.asarray(initial["feature_names"]).tolist()]
    target_names = [str(name) for name in initial["target_names"]]

    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("Dimensoes inconsistentes entre X e y retornados por read_data().")
    if len(X) < args.folds:
        raise ValueError(f"O dataset tem {len(X)} linhas, menos que {args.folds} folds.")

    all_runs: list[dict[str, Any]] = []
    model_fold_metrics: dict[str, list[dict[str, float]]] = {}

    for repetition, seed in enumerate(seeds, start=1):
        splitter = KFold(n_splits=args.folds, shuffle=True, random_state=seed)
        for model_name, estimator in build_models(seed).items():
            for fold_number, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
                estimator.fit(X[train_idx], y[train_idx])
                predictions = np.asarray(estimator.predict(X[test_idx])).reshape(-1)
                actual = y[test_idx]
                metrics = regression_metrics(actual, predictions)
                model_fold_metrics.setdefault(model_name, []).append(metrics)

                # Detailed out-of-fold records make the JSON useful for later analysis.
                records = []
                for local_pos, dataset_idx in enumerate(test_idx):
                    actual_value = float(actual[local_pos])
                    predicted_value = float(predictions[local_pos])
                    abs_error = abs(actual_value - predicted_value)
                    pct_error = (
                        abs_error / abs(actual_value) * 100
                        if abs(actual_value) > np.finfo(float).eps
                        else None
                    )
                    records.append({
                        "dataset_row_index": int(dataset_idx),
                        "actual": actual_value,
                        "predicted": predicted_value,
                        "residual_actual_minus_predicted": actual_value - predicted_value,
                        "absolute_error": abs_error,
                        "absolute_percentage_error": pct_error,
                        "features": {
                            feature_names[j]: float(X[dataset_idx, j])
                            for j in range(len(feature_names))
                        },
                    })

                all_runs.append({
                    "repetition": repetition,
                    "seed": seed,
                    "fold": fold_number,
                    "model": model_name,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "metrics": metrics,
                    "predictions": records,
                })

    metric_names = ["r2", "rmse", "mape_percent", "mae"]
    summary: dict[str, Any] = {}
    for model_name, metric_rows in model_fold_metrics.items():
        summary[model_name] = {}
        for metric in metric_names:
            values = np.asarray([row[metric] for row in metric_rows], dtype=float)
            summary[model_name][metric] = {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
                "min": float(np.nanmin(values)),
                "max": float(np.nanmax(values)),
                "n_fold_scores": int(np.sum(np.isfinite(values))),
            }

    result = {
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": Path(__file__).name,
            "data_reader": str(reader_path.relative_to(ROOT)),
            "dataset_name": initial.get("name"),
            "reference": initial.get("reference"),
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "feature_names": feature_names,
            "target_names": target_names,
            "target": target_names[0] if target_names else None,
            "target_task": "regression",
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "data_loading_note": (
                "read_data() supplies a train/test partition; both partitions were "
                "recombined to use all cleaned rows for repeated K-fold CV."
            ),
        },
        "configuration": {
            "cross_validation": "Repeated shuffled KFold",
            "n_splits": args.folds,
            "n_repetitions": len(seeds),
            "seeds": seeds,
            "models": {
                "linear_regression": "sklearn LinearRegression",
                "knn_regressor": "StandardScaler + KNeighborsRegressor(n_neighbors=5, weights=distance)",
                "support_vector_regressor": "StandardScaler + SVR(RBF, C=1.0, epsilon=0.1); regression equivalent of SVC",
                "random_forest_regressor": "RandomForestRegressor(n_estimators=300)",
            },
            "metrics": ["R2", "RMSE", "MAPE (%)", "MAE"],
            "mape_zero_target_handling": "zero-target rows excluded from MAPE; percentage error is null for such rows",
        },
        "summary_by_model": summary,
        "fold_results": all_runs,
    }

    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(json_safe(result), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

    print(f"Dataset: {len(X)} amostras, {X.shape[1]} variaveis; {len(seeds)} repeticoes x {args.folds} folds.")
    print(f"JSON salvo em: {output_path}")
    print("\nResumo (media das pontuacoes dos folds):")
    for model_name, metrics in summary.items():
        print(
            f"{model_name:28s} "
            f"R2={metrics['r2']['mean']:.4f} +/- {metrics['r2']['std']:.4f} | "
            f"RMSE={metrics['rmse']['mean']:.4f} +/- {metrics['rmse']['std']:.4f} | "
            f"MAPE={metrics['mape_percent']['mean']:.2f}% +/- {metrics['mape_percent']['std']:.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
