"""Unified PyCaret + Optuna + MLflow training, evaluation, and explainability engine."""

import os
import re
import shutil
import tempfile

import matplotlib.pyplot as plt
import missingno as msn
import mlflow
import numpy as np
import optuna
import pandas as pd
import pycaret
import seaborn as sns
import shap
from cycler import cycler
from matplotlib.colors import to_hex
from optuna.visualization import matplotlib as optuna_mpl
from pycaret.regression import (
    compare_models,
    create_model,
    finalize_model,
    get_config,
    plot_model,
    predict_model,
    pull,
    save_model,
    setup,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score


def get_available_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def sanitize_metric_name(name):
    name = name.strip().replace(" ", "_").replace("(", "").replace(")", "")
    return re.sub(r"[^0-9a-zA-Z_\-\./]", "_", name)


def log_series_metrics(series, prefix):
    for name, value in series.items():
        if name != "Model" and pd.api.types.is_number(value) and np.isfinite(value):
            mlflow.log_metric(f"{prefix}_{sanitize_metric_name(str(name).lower())}", float(value))


def get_estimator(model):
    return model[-1] if hasattr(model, "steps") else model


def run_baseline_comparison(cfg, log_df):
    top = compare_models(
        sort=cfg.get("compare_sort", "R2"),
        n_select=cfg.get("compare_n_top", 8),
        exclude=cfg.get("compare_exclude") or None,
        budget_time=cfg.get("compare_budget_min"),
        errors="ignore",
    )
    top = top if isinstance(top, list) else [top]
    leaderboard = pull()
    log_df(leaderboard, "baseline_cv_leaderboard.csv", folder="tables")
    for rank, (code, row) in enumerate(leaderboard.head(len(top)).iterrows(), start=1):
        log_series_metrics(row, f"baseline_top{rank}_{code}_cv")

    rows = []
    for rank, m in enumerate(top, start=1):
        predict_model(m)
        h = pull().iloc[0].to_dict()
        h["Rank"] = rank
        h["Model"] = type(get_estimator(m)).__name__
        rows.append(h)
        log_series_metrics(pd.Series(h), f"baseline_top{rank}_holdout")

    holdout_tbl = pd.DataFrame(rows).set_index("Rank")
    log_df(holdout_tbl, "baseline_holdout_results.csv", folder="tables")
    return leaderboard, holdout_tbl


def tune_rf_optuna(X, y, groups, n_trials, sample_n, cv_folds, n_jobs, seed):
    rng = np.random.RandomState(seed)
    pos = rng.choice(len(X), size=min(sample_n, len(X)), replace=False)
    Xs, ys, gs = X.iloc[pos], y.iloc[pos], np.asarray(groups)[pos]

    def objective(trial):
        rf = RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 100, 300, step=100),
            max_depth=trial.suggest_int("max_depth", 8, 30),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 3, 50, log=True),
            max_features=trial.suggest_float("max_features", 0.4, 1.0),
            max_samples=trial.suggest_float("max_samples", 0.3, 0.8),
            n_jobs=n_jobs,
            random_state=seed,
        )
        return cross_val_score(rf, Xs, ys, groups=gs, cv=GroupKFold(cv_folds), scoring="r2").mean()

    def mlflow_callback(study, trial):
        with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
            mlflow.log_params(trial.params)
            if trial.value is not None:
                mlflow.log_metric("cv_r2", trial.value)
            if trial.duration is not None:
                mlflow.log_metric("duration_s", trial.duration.total_seconds())
        if trial.value is not None:
            mlflow.log_metric("optuna_trial_cv_r2", trial.value, step=trial.number)
            mlflow.log_metric("optuna_best_so_far", study.best_value, step=trial.number)
            print(f"  trial {trial.number:03d}  r2={trial.value:.4f}  best={study.best_value:.4f}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, callbacks=[mlflow_callback])
    return study, len(Xs)


def train_ml_model(dataframe, cols, fcols, cfg, run_name="sample_run", original_rows=0, final_rows=0):
    target, gcol, seed = cfg["target"], cfg["group_col"], cfg["seed"]
    n_jobs = get_available_cores()
    tmp_dir = tempfile.mkdtemp(prefix="mlrun_")

    def log_fig(name, fig=None, folder="plots", dpi=150):
        path = os.path.join(tmp_dir, name)
        (fig or plt.gcf()).savefig(path, bbox_inches="tight", dpi=dpi)
        plt.close("all")
        mlflow.log_artifact(path, artifact_path=folder)

    def log_df(df, name, folder="tables", index=True):
        path = os.path.join(tmp_dir, name)
        df.to_csv(path, index=index)
        mlflow.log_artifact(path, artifact_path=folder)

    gss = GroupShuffleSplit(n_splits=1, test_size=cfg["holdout_frac"], random_state=seed)
    tr_idx, te_idx = next(gss.split(dataframe, groups=dataframe[gcol]))
    train_df = dataframe.iloc[tr_idx].reset_index(drop=True)
    test_df = dataframe.iloc[te_idx].reset_index(drop=True)
    assert set(train_df[gcol]).isdisjoint(set(test_df[gcol])), "Animal leakage detected in holdout split"

    orig_feats = [c for c in cols if c not in (target, gcol)]
    sel_feats = [c for c in fcols if c not in (target, gcol)]

    while mlflow.active_run():
        mlflow.end_run()

    try:
        with mlflow.start_run(run_name=run_name):
            rows_dropped = original_rows - final_rows
            mlflow.set_tags({
                "pycaret_version": pycaret.__version__,
                "cv_strategy": f"GroupKFold({gcol})",
                "holdout_split": f"GroupShuffleSplit({gcol})",
                "tuner": "optuna-direct (TPE)",
                "model_family": "RandomForestRegressor",
            })
            mlflow.log_params({f"cfg_{k}": v for k, v in cfg.items()})
            mlflow.log_params({
                "n_jobs": n_jobs,
                "n_original_features": len(orig_feats),
                "n_selected_features": len(sel_feats),
                "feature_selector": f"SelectKBest(r_regression,k={len(sel_feats)})",
            })
            mlflow.log_dict({"original_features": orig_feats, "selected_features": sel_feats}, "features.json")
            mlflow.log_metrics({
                "original_row_count": float(original_rows),
                "final_row_count": float(final_rows),
                "rows_dropped": float(rows_dropped),
                "n_train_rows": float(len(train_df)),
                "n_holdout_rows": float(len(test_df)),
                "n_train_animals": float(train_df[gcol].nunique()),
                "n_holdout_animals": float(test_df[gcol].nunique()),
            })

            setup(
                data=train_df,
                test_data=test_df,
                target=target,
                index=False,
                fold_strategy="groupkfold",
                fold_groups=gcol,
                fold=cfg["setup_folds"],
                ignore_features=[gcol],
                normalize=False,
                multicollinearity_threshold=0.8,
                n_jobs=n_jobs,
                session_id=seed,
            )

            X_tr = get_config("X_train_transformed")
            y_tr = get_config("y_train_transformed")
            groups = np.asarray(get_config("fold_groups_param"))

            assert gcol not in X_tr.columns, f"{gcol} leaked into features"
            mlflow.log_dict({"model_input_columns": list(X_tr.columns)}, "model_input_columns.json")

            baseline_holdout = pd.DataFrame()
            if cfg.get("run_baseline_comparison", False):
                print("Running PyCaret baseline model comparison...")
                try:
                    _, baseline_holdout = run_baseline_comparison(cfg, log_df)
                except Exception as e:
                    print(f"Baseline comparison failed: {e}")

            print(f"Optuna search ({cfg['n_trials']} trials, {n_jobs} cores)...")
            study, n_sub = tune_rf_optuna(
                X_tr, y_tr, groups,
                n_trials=cfg["n_trials"], sample_n=cfg["tune_sample"],
                cv_folds=cfg["tune_folds"], n_jobs=n_jobs, seed=seed,
            )
            best_params = study.best_params
            mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
            mlflow.log_metrics({"optuna_best_cv_r2": study.best_value, "optuna_subsample_rows": float(n_sub)})
            log_df(study.trials_dataframe(), "optuna_trials.csv", index=False)

            for fn, fname in [
                (optuna_mpl.plot_optimization_history, "optuna_history.png"),
                (optuna_mpl.plot_param_importances, "optuna_param_importance.png"),
            ]:
                try:
                    ax = fn(study)
                    log_fig(fname, fig=ax.figure)
                except Exception as e:
                    print(f"Could not log Optuna plot '{fname}': {e}")

            print("Fitting final model with best params...")
            tuned_best = create_model("rf", n_jobs=n_jobs, **best_params)
            cv_df = pull()
            log_df(cv_df, "cv_results.csv")
            summary_rows = [i for i in cv_df.index if str(i) in ("Mean", "Std", "SD")]
            for label, prefix in [("Mean", "cv_mean"), ("Std", "cv_std"), ("SD", "cv_std")]:
                if label in cv_df.index:
                    log_series_metrics(cv_df.loc[label], prefix)
            for step, (_, row) in enumerate(cv_df.drop(index=summary_rows).iterrows()):
                for m, v in row.items():
                    if pd.api.types.is_number(v):
                        mlflow.log_metric(f"cv_fold_{sanitize_metric_name(str(m).lower())}", float(v), step=step)

            holdout = predict_model(tuned_best)
            hold_df = pull()
            log_df(hold_df, "holdout_results.csv")
            log_series_metrics(hold_df.iloc[0], "holdout")

            residuals = holdout[target] - holdout["prediction_label"]
            residual_std = float(np.std(residuals, ddof=1))
            mlflow.log_metrics({
                "residual_std": residual_std,
                "prediction_margin_error_95": 1.96 * residual_std,
                "residual_mean_bias": float(residuals.mean()),
                "residual_p025": float(residuals.quantile(0.025)),
                "residual_p975": float(residuals.quantile(0.975)),
            })

            if len(baseline_holdout):
                tuned_row = hold_df.iloc[0].to_dict()
                tuned_row["Model"] = "RF (Optuna-tuned)"
                tuned_row["Rank"] = "tuned"
                summary = pd.concat([baseline_holdout.reset_index(), pd.DataFrame([tuned_row])], ignore_index=True)
                log_df(summary, "model_comparison_holdout.csv", index=False)

            VIR = plt.get_cmap("viridis")
            c_dark, c_mid, c_light = (to_hex(VIR(x)) for x in (0.15, 0.5, 0.85))
            plot_kwargs = {
                "residuals": {"train_color": c_dark, "test_color": c_light, "line_color": c_mid, "train_alpha": 0.5, "test_alpha": 0.5},
                "error": {"point_color": c_mid, "line_color": c_dark},
                "feature": {},
            }
            vir_rc = {
                "axes.prop_cycle": cycler(color=[to_hex(VIR(x)) for x in np.linspace(0.1, 0.9, 6)]),
                "image.cmap": "viridis",
            }
            for pt in ["feature", "residuals", "error"]:
                try:
                    with plt.rc_context(vir_rc):
                        plot_path = plot_model(tuned_best, plot=pt, save=True, plot_kwargs=plot_kwargs[pt])
                    if plot_path:
                        mlflow.log_artifact(plot_path, artifact_path="plots")
                        os.remove(plot_path)
                except Exception as e:
                    print(f"Could not log plot '{pt}': {e}")
                plt.close("all")

            est = get_estimator(tuned_best)
            X_te = get_config("X_test_transformed")
            y_te = get_config("y_test_transformed")
            rng = np.random.RandomState(seed)

            try:
                pos = rng.choice(len(X_te), min(cfg["shap_sample"], len(X_te)), replace=False)
                Xsh = X_te.iloc[pos]
                sv = shap.TreeExplainer(est).shap_values(Xsh, check_additivity=False)
                plt.figure()
                shap.summary_plot(sv, Xsh, show=False)
                log_fig("shap_summary.png")
                plt.figure()
                shap.summary_plot(sv, Xsh, plot_type="bar", show=False)
                log_fig("shap_bar.png")
                shap_imp = pd.DataFrame({
                    "feature": Xsh.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)
                }).sort_values("mean_abs_shap", ascending=False)
                log_df(shap_imp, "shap_importance.csv", index=False)
            except Exception as e:
                print(f"Could not log SHAP plots: {e}")
            plt.close("all")

            try:
                pos = rng.choice(len(X_te), min(cfg["pfi_sample"], len(X_te)), replace=False)
                pfi = permutation_importance(
                    est, X_te.iloc[pos], y_te.iloc[pos],
                    n_repeats=5, scoring="r2", random_state=seed, n_jobs=1,
                )
                pfi_df = pd.DataFrame({
                    "feature": X_te.columns,
                    "importance_mean": pfi.importances_mean,
                    "importance_std": pfi.importances_std,
                }).sort_values("importance_mean")
                plt.figure(figsize=(8, max(4, 0.35 * len(pfi_df))))
                plt.barh(pfi_df["feature"], pfi_df["importance_mean"], xerr=pfi_df["importance_std"])
                plt.xlabel("Drop in R2 when shuffled")
                plt.title("Permutation importance (holdout sample)")
                log_fig("pfi.png")
                log_df(pfi_df.iloc[::-1], "pfi_importance.csv", index=False)
            except Exception as e:
                print(f"Could not log permutation importance: {e}")
            plt.close("all")

            try:
                sample = dataframe.drop(columns=[gcol]).sample(min(50_000, len(dataframe)), random_state=seed)
                ax = msn.matrix(sample, figsize=(10, 6))
                plt.title("Missing Values Matrix", fontsize=14)
                log_fig("missingno_matrix.png", fig=ax.figure, dpi=200)
            except Exception as e:
                print(f"Could not log missingno plot: {e}")

            try:
                corr = dataframe.select_dtypes(include=["number"]).corr()
                plt.figure(figsize=(12, 10))
                sns.heatmap(corr, annot=True, fmt=".2f", linewidth=0.5)
                plt.title("Correlation Heatmap", fontsize=14)
                log_fig("correlation_matrix.png", dpi=200)
            except Exception as e:
                print(f"Could not log correlation plot: {e}")

            model_base = os.path.join(tmp_dir, f"model_{run_name}")
            save_model(tuned_best, model_base)
            mlflow.log_artifact(model_base + ".pkl", artifact_path="model")
            try:
                mlflow.sklearn.log_model(tuned_best, "sklearn_model")
            except Exception as e:
                print(f"Could not log sklearn flavour: {e}")

            if cfg.get("finalize", True):
                try:
                    X_all = get_config("X")
                    fg = pd.Series(get_config("fold_groups_param")).astype(object)
                    groups_all = fg.reindex(X_all.index).fillna("holdout")
                    final_model = finalize_model(tuned_best, groups=groups_all)
                    final_base = os.path.join(tmp_dir, f"final_{run_name}")
                    save_model(final_model, final_base)
                    mlflow.log_artifact(final_base + ".pkl", artifact_path="model_final")
                except Exception as e:
                    print(f"Could not finalize model: {e}")

        print(f"Finished run '{run_name}' (dropped {rows_dropped} rows)")
    finally:
        plt.close("all")
        shutil.rmtree(tmp_dir, ignore_errors=True)
