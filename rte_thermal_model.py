"""
Round-Trip Efficiency Regression SUPERMODEL
-----------------------------------------------------------------------------
Goals:
- Stay notebook-friendly (clear, linear steps; **no sklearn Pipeline**)
- Train an ensemble over many random seeds (default: 50)
- **Simple average** for regression; no ties to break
- **Optional Hyperparameter Optimization (HPO)** for SVR via RandomizedSearchCV
- **Deterministic per-seed** initialization (env + numpy + python random)
- **Single global scaler** (for SVR/MLP) saved via **pickle** as `scaler.pkl`

CLI examples:
    python supermodel.py --csv cleaned_data.csv --target round_trip_efficiency_thermal --seeds 50 --hpo --save_dir artifacts/supermodel
    python supermodel.py --csv cleaned_data.csv --target round_trip_efficiency_carnot --model rf  --seeds 50 --save_dir artifacts/supermodel

Notebook usage: import functions and run step-by-step.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import os
import random as rn
import pickle

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

# Use a non-interactive backend to avoid Tkinter/thread errors in CLI runs
try:
    import matplotlib
    matplotlib.use("Agg")  # headless backend
except Exception:
    pass
import matplotlib.pyplot as plt
plt.ioff()


# ====================== BASIC CONFIG (edit here) ======================
DEFAULT_CSV = r"c:\Users\DataLab\Documents\sandewirm_ROTM\data_analysis\simulation_cleaned.csv"
DEFAULT_TARGET = "round_trip_efficiency_thermal"  # or "round_trip_efficiency_carnot"
# =====================================================================


@dataclass
class SuperConfig:
    model: str = "svr"          # "svr", "rf", "mlp"
    seeds: int = 25
    test_size: float = 0.2
    split_seed: int = 42
    scale_inputs: bool = True
    hpo: bool = False
    save_dir: str | None = None
    target: str = DEFAULT_TARGET
    exclude_cols: List[str] | None = None  # NEW


# ------------------- Utilities -------------------
def set_deterministic_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    np.random.seed(seed)
    rn.seed(seed)


def load_and_prepare(csv_path: str, target: str, exclude_cols: List[str] | None = None) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.read_csv(csv_path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {csv_path}")

    # Feature selection: numeric columns only, drop target and any other efficiency columns to avoid leakage.
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Avoid leakage from the other RTE columns
    other_eff_cols = [c for c in numeric_cols if c.startswith("round_trip_efficiency_") and c != target]
    drop_set = set(other_eff_cols)
    if exclude_cols:
        drop_set.update(exclude_cols)
    feature_cols = [c for c in numeric_cols if c not in drop_set.union({target})]

    # Drop rows with NaNs in features/target
    df = df.dropna(subset=feature_cols + [target])
    return df, feature_cols


def split_data(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    test_size: float = 0.2,
    split_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = df[feature_cols].to_numpy()
    y = df[target_col].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=split_seed
    )
    return X_train, X_test, y_train, y_test


def maybe_scale(
    X_train: np.ndarray, X_test: np.ndarray, use_scaler: bool
) -> Tuple[np.ndarray, np.ndarray, StandardScaler | None]:
    if not use_scaler:
        return X_train, X_test, None
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


# ------------------- Hyperparameter Optimization (SVR) -------------------
def OptimizedSVR(seed: int) -> RandomizedSearchCV:
    # Broad-but-reasonable param space for SVR regression
    random_grid = {
        "kernel": ["rbf", "poly", "sigmoid", "linear"],
        "C": np.linspace(0.1, 20, 60),
        "epsilon": np.linspace(1e-4, 0.2, 30),
        "gamma": ["scale", "auto"] + list(np.logspace(-4, 1, 12)),
        "degree": [2, 3, 4, 5],
        "coef0": [0.0, 0.1, 0.5, 1.0],
        "tol": [1e-3, 1e-4, 1e-5],
    }
    svr = SVR()
    clf = RandomizedSearchCV(
        estimator=svr,
        param_distributions=random_grid,
        n_iter=100,
        cv=5,
        verbose=0,
        random_state=seed,
        n_jobs=-1,
        scoring="r2",
    )
    return clf


def build_model(model: str, seed: int, hpo: bool = False):
    if model == "svr":
        return OptimizedSVR(seed) if hpo else SVR(kernel="rbf", C=3.0, gamma="scale", epsilon=1e-3)
    elif model == "rf":
        return RandomForestRegressor(n_estimators=400, max_depth=None, random_state=seed, n_jobs=-1)
    elif model == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=seed,
            verbose=False,
        )
    else:
        raise ValueError("Unknown model; choose 'svr', 'rf', or 'mlp'.")


# ------------------- Ensemble training & averaging -------------------
def train_supermodel(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    seeds: Sequence[int],
    hpo: bool,
) -> List[object]:
    models = []
    for s in seeds:
        set_deterministic_seed(s)
        clf = build_model(model_name, seed=s, hpo=hpo)
        clf.fit(X_train, y_train)
        models.append(clf)
    return models


def average_predictions(
    models: Sequence[object],
    X: np.ndarray,
) -> np.ndarray:
    preds = np.column_stack([m.predict(X) for m in models])  # [n_samples, n_models]
    return preds.mean(axis=1)


# ------------------- Metrics & plotting -------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    # Compat with older sklearn: compute RMSE manually
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {"r2": float(r2), "mae": float(mae), "rmse": rmse}


def plot_parity(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path, title: str) -> None:
    try:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(y_true, y_pred, s=12, alpha=0.6, edgecolors="none")
        min_v = min(y_true.min(), y_pred.min())
        max_v = max(y_true.max(), y_pred.max())
        ax.plot([min_v, max_v], [min_v, max_v], "k--", lw=1)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.set_title(title)
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"[PLOT] failed to save parity plot: {e}")


# ------------------- Orchestrator -------------------
def run_supermodel(
    csv_path: str,
    cfg: SuperConfig,
) -> dict:
    # 0) load & features
    df, feature_cols = load_and_prepare(csv_path, cfg.target, exclude_cols=cfg.exclude_cols)  # pass exclude_cols
    print(f"[DATA] shape={df.shape}, features={len(feature_cols)}, target='{cfg.target}'")

    # 1) split
    X_train, X_test, y_train, y_test = split_data(
        df, feature_cols, cfg.target, test_size=cfg.test_size, split_seed=cfg.split_seed
    )

    # 2) scale (recommended for SVR/MLP)
    use_scaler = cfg.scale_inputs and (cfg.model in ["svr", "mlp"])
    Xtr, Xte, scaler = maybe_scale(X_train, X_test, use_scaler=use_scaler)

    # 3) build seeds
    seed_list = list(range(cfg.seeds))

    # 4) train ensemble
    models = train_supermodel(Xtr, y_train, cfg.model, seed_list, hpo=cfg.hpo)

    # 5) ensemble inference
    y_pred_ens = average_predictions(models, Xte)

    # 6) metrics
    metrics = compute_metrics(y_test, y_pred_ens)
    print(f"[ENSEMBLE] model={cfg.model} n_models={len(models)} hpo={cfg.hpo}")
    print(f"  R2={metrics['r2']:.4f}  MAE={metrics['mae']:.6f}  RMSE={metrics['rmse']:.6f}")

    # 6a) per-member metrics
    member_metrics = []
    for i, m in enumerate(models):
        y_hat_i = m.predict(Xte)
        mi = compute_metrics(y_test, y_hat_i)
        member_metrics.append(mi)
    if member_metrics:
        mean_r2 = float(np.mean([m["r2"] for m in member_metrics]))
        std_r2 = float(np.std([m["r2"] for m in member_metrics]))
        mean_rmse = float(np.mean([m["rmse"] for m in member_metrics]))
        std_rmse = float(np.std([m["rmse"] for m in member_metrics]))
        print(f"[MEMBERS] R2 mean={mean_r2:.4f} ± {std_r2:.4f}, RMSE mean={mean_rmse:.6f} ± {std_rmse:.6f}")

    # 7) save artifacts (models, scaler, manifest, parity plot)
    out_dir = Path(cfg.save_dir) if cfg.save_dir else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, m in enumerate(models):
        joblib.dump(m, out_dir / f"{cfg.model}_seed{i:03d}.joblib")

    scaler_path = None
    if scaler is not None:
        scaler_path = out_dir / "scaler.pkl"
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)

    parity_path = out_dir / f"parity_{cfg.model}.png"
    plot_parity(
        y_test,
        y_pred_ens,
        save_path=parity_path,
        title=f"Parity: {cfg.model} (n={len(models)}, hpo={cfg.hpo})",
    )

    labels = {"target": cfg.target, "n_features": len(feature_cols)}

    manifest = (
        f"model={cfg.model}\n"
        f"seeds={cfg.seeds}\n"
        f"split_seed={cfg.split_seed}\n"
        f"hpo={cfg.hpo}\n"
        f"target={cfg.target}\n"
        f"n_features={len(feature_cols)}\n"
        f"metrics.r2={metrics['r2']}\n"
        f"metrics.mae={metrics['mae']}\n"
        f"metrics.rmse={metrics['rmse']}\n"
    )
    (out_dir / "manifest.txt").write_text(manifest)
    print(f"[SAVE] models (+ scaler if used) and plots saved to: {out_dir}")

    return {
        "metrics": metrics,
        "n_models": len(models),
        "n_test": int(len(y_test)),
        "model": cfg.model,
        "hpo": bool(cfg.hpo),
        "target": cfg.target,
        "features": labels,
        "parity_plot_path": str(parity_path),
        "scaler_path": str(scaler_path) if scaler_path else None,
    }


def run_all_models(csv_path: str, base_cfg: SuperConfig) -> Dict[str, dict]:
    results = {}
    for model in ["svr", "rf", "mlp"]:
        # Create a per-model save directory to avoid artifact collisions (e.g., scaler.pkl)
        model_save_dir = None
        if base_cfg.save_dir:
            model_save_dir = str(Path(base_cfg.save_dir) / model)
        cfg = SuperConfig(
            model=model,
            seeds=base_cfg.seeds,
            test_size=base_cfg.test_size,
            split_seed=base_cfg.split_seed,
            scale_inputs=base_cfg.scale_inputs,
            hpo=(base_cfg.hpo if model == "svr" else False),
            save_dir=model_save_dir,
            target=base_cfg.target,
            exclude_cols=base_cfg.exclude_cols,
        )
        print(f"\n=== Running model: {model} ===")
        results[model] = run_supermodel(csv_path, cfg)
    return results
