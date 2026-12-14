"""End-to-end training CLI.

Pipeline: load -> parse -> hold-out split -> CV zoo comparison on the
training part -> tune the top-2 candidates -> evaluate on the untouched
hold-out -> refit winner on all data -> conformal calibration from
out-of-fold residuals -> versioned artifact + registry + metrics report.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

from . import __version__
from .config import (
    CV_FOLDS,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    REGISTRY_PATH,
    TARGET,
    TEST_SIZE,
    TrainConfig,
    ensure_dirs,
)
from .data import load_modelling_frame
from .models import available_models, evaluate_zoo, regression_metrics, tune_model


def _feature_importance(estimator) -> list[dict]:
    """Top features from a fitted pipeline when the final model exposes them."""
    try:
        pipe = getattr(estimator, "regressor_", None) or estimator.regressor
        names = list(pipe.named_steps["features"].get_feature_names_out())
        model = pipe.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            values = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            values = np.abs(np.asarray(model.coef_).ravel())
        else:
            return []
    except Exception:
        return []
    order = np.argsort(values)[::-1][:15]
    return [{"feature": names[i], "importance": round(float(values[i]), 4)} for i in order]


def _write_model_card(metadata: dict) -> None:
    from .config import REPORTS_DIR

    hold = metadata["holdout_metrics"]
    card = "\n".join([
        "# Model Card — Used-Car Price Predictor",
        "",
        f"- **Model:** {metadata['model_name']} (log-target pipeline, leak-free features)",
        f"- **Trained:** {metadata['trained_at']} · package v{metadata['package_version']} · rows: {metadata['n_rows']}",
        f"- **Artifact:** `{metadata.get('versioned_path', 'artifacts/best_model.joblib')}`",
        "",
        "## Performance (INR Lakhs)",
        "",
        (
            f"- Hold-out MAE **{hold['MAE_lakh']:.2f}** · RMSE **{hold['RMSE_lakh']:.2f}** · "
            f"MAPE **{hold['MAPE_pct']:.1f}%** · R² **{hold['R2']:.3f}**"
        ),
        f"- Out-of-fold MAE **{metadata['oof_metrics']['MAE_lakh']:.2f}** · R² **{metadata['oof_metrics']['R2']:.3f}**",
        (
            f"- Conformal 80% interval: log-space ±{metadata['conformal_q80_log']:.3f} "
            f"(hold-out empirical coverage **{metadata.get('holdout_coverage_80', float('nan')):.1%}**, target 80%)"
        ),
        "",
        "## Intended use / limitations",
        "",
        "- Trained on a ~2019–2020 Indian used-car snapshot; retrain on fresh data before production pricing.",
        "- `New_Price` is 86% missing in source data and group-imputed; predictions for rare/new models rely on fallbacks.",
        "- Intervals are marginal (average) coverage, not conditional per segment.",
        "",
    ])
    (REPORTS_DIR / "model_card.md").write_text(card, encoding="utf-8")


def run_training(config: TrainConfig) -> dict:
    ensure_dirs()
    df = load_modelling_frame()

    from .report import validate_frame

    checks = validate_frame(df)
    print("Data-quality gates:")
    print(checks.to_string(index=False))
    if not bool(checks.loc[checks["check"] == "required_columns_present", "passed"].iloc[0]):
        raise SystemExit("Required columns missing — aborting training (see gates above).")
    X, y = df.drop(columns=[TARGET]), df[TARGET].to_numpy(dtype=float)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state
    )
    print(f"Rows: {len(df)} | train: {len(X_tr)} | hold-out: {len(X_te)}")

    print("Cross-validated comparison (out-of-fold, INR Lakhs):")
    comparison = evaluate_zoo(X_tr, y_tr, names=config.models or None,
                              n_splits=config.n_splits, random_state=config.random_state)
    print(comparison.to_string(index=False))
    best_params: dict = {}
    tuned_scores: dict[str, float] = {}
    if config.tune:
        # Tune the top-2 CV candidates and pick by tuned CV score (log-target MAE).
        candidates = comparison.head(2)["model"].astype(str).tolist()
        estimator = None
        best_name = candidates[0]
        for cand in candidates:
            print(f"\nTuning {cand} ...")
            tuned = tune_model(cand, X_tr, y_tr, n_iter=config.tune_iter,
                               n_splits=config.n_splits, random_state=config.random_state)
            tuned_scores[cand] = tuned["best_score_log_mae"]
            print(f"  {cand} best log-MAE: {tuned['best_score_log_mae']:.4f} params: {tuned['best_params']}")
            if estimator is None or tuned["best_score_log_mae"] < tuned_scores[best_name]:
                best_name, estimator = cand, tuned["estimator"]
                best_params = {k: (float(v) if isinstance(v, (np.floating,)) else v)
                               for k, v in tuned["best_params"].items()}
        print(f"\nTuned winner: {best_name} {best_params}")
    else:
        from .models import make_model

        best_name = str(comparison.iloc[0]["model"])
        estimator = make_model(best_name, config.random_state)
        estimator.fit(X_tr, y_tr)

    holdout = regression_metrics(y_te, estimator.predict(X_te))
    train_metrics = regression_metrics(y_tr, estimator.predict(X_tr))
    print(f"\nHold-out ({best_name}): {holdout}")
    print(f"Train    ({best_name}): {train_metrics}")

    # Refit the winning configuration on all data for the shipped artifact.
    final = clone(estimator)
    final.fit(X, y)

    # Split-conformal calibration (80%): quantile of |log residuals| from
    # out-of-fold predictions on all data. Intervals: exp(log_pred ± q).
    print("Calibrating conformal intervals (out-of-fold) ...")
    cv = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_state)
    oof = cross_val_predict(clone(final), X, y, cv=cv)
    abs_log_resid = np.abs(np.log(np.clip(y, 1e-9, None)) - np.log(np.clip(oof, 1e-9, None)))
    level = 0.80
    q_level = min(1.0, np.ceil((len(y) + 1) * level) / len(y))
    conformal_q = float(np.quantile(abs_log_resid, q_level))
    oof_metrics = regression_metrics(y, oof)
    print(f"  conformal q80 (log space): {conformal_q:.4f} | OOF MAE: {oof_metrics['MAE_lakh']:.3f}")

    # Empirical hold-out coverage of the 80% interval (honest check).
    hold_preds = np.clip(estimator.predict(X_te), 1e-9, None)
    covered = np.abs(np.log(np.clip(y_te, 1e-9, None)) - np.log(hold_preds)) <= conformal_q
    holdout_coverage = float(covered.mean())
    print(f"  hold-out interval coverage: {holdout_coverage:.1%} (target 80%)")

    # Per-feature medians of the engineered matrix (ablation-explainer baseline).
    pipe = getattr(final, "regressor_", None) or final.regressor
    feats = pipe.named_steps["features"]
    feature_medians = {k: float(v) for k, v in feats.transform(X).median().items()}

    metadata = {
        "model_name": best_name,
        "best_params": best_params,
        "holdout_metrics": holdout,
        "train_metrics": train_metrics,
        "cv_comparison": comparison.to_dict(orient="records"),
        "feature_importance": _feature_importance(final),
        "tuned_scores_log_mae": tuned_scores,
        "conformal_q80_log": conformal_q,
        "interval_level": level,
        "holdout_coverage_80": holdout_coverage,
        "feature_medians": feature_medians,
        "validation_checks": checks.to_dict(orient="records"),
        "oof_metrics": oof_metrics,
        "n_rows": len(df),
        "trained_at": datetime.now(UTC).isoformat(),
        "package_version": __version__,
    }
    # Versioned path decided before dumping so artifact metadata is complete.
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    versioned_path = MODELS_DIR / f"{stamp}_{best_name}.joblib"
    metadata["versioned_path"] = str(versioned_path)
    artifact = {"estimator": final, "metadata": metadata}
    joblib.dump(artifact, MODEL_PATH)
    joblib.dump(artifact, versioned_path)
    registry_entry = {
        "versioned_path": str(versioned_path),
        "model_name": best_name,
        "holdout_mae_lakh": holdout["MAE_lakh"],
        "oof_mae_lakh": oof_metrics["MAE_lakh"],
        "trained_at": metadata["trained_at"],
    }
    with open(REGISTRY_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(registry_entry, default=str) + "\n")
    comparison.to_csv(METRICS_PATH.with_name("model_comparison.csv"), index=False)
    METRICS_PATH.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    _write_model_card(metadata)
    print(f"\nSaved artifact -> {MODEL_PATH}")
    print(f"Saved metrics  -> {METRICS_PATH}")
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the used-car price model.")
    parser.add_argument("--models", nargs="*", default=None,
                        help=f"Candidate models (default: all — {', '.join(available_models())})")
    parser.add_argument("--no-tune", action="store_true", help="Skip hyper-parameter tuning")
    parser.add_argument("--tune-iter", type=int, default=20)
    parser.add_argument("--n-splits", type=int, default=CV_FOLDS)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    args = parser.parse_args(argv)

    config = TrainConfig(
        n_splits=args.n_splits,
        test_size=args.test_size,
        tune=not args.no_tune,
        tune_iter=args.tune_iter,
        models=args.models or [],
    )
    run_training(config)


if __name__ == "__main__":
    main()
