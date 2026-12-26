"""SF Airbnb: correlation + PCA (85-90 % variance) + CV + leakage / overfit / underfit tests.

    spark-submit --master spark://airbnb-spark-master:7077 /workspace/src/sf_main.py
    SF_QUICK=1 spark-submit ... sf_main.py          # small grids, ~5x faster (smoke test)
"""

import os
import json

import sf_config as cfg
from sf_prep import load_and_clean
from sf_models import get_specs, cross_validate, refit
import sf_analysis as A
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel


def main():
    spark = cfg.build_spark_session()
    num = cfg.NUMERIC_FEATURES

    print("=== 1. Loading & cleaning ===")
    df = load_and_clean(spark, cfg.DATA_PATH)
    if cfg.SAMPLE < 1.0:
        df = df.sample(False, cfg.SAMPLE, seed=cfg.SEED).cache()
        print(f"[smoke test] using {cfg.SAMPLE:.0%} of the rows: {df.count()}")

    print("\n=== 2. Splits: train/test 80/20, then fit/validation inside train ===")
    train_df, test_df = df.randomSplit([cfg.TRAIN_RATIO, 1 - cfg.TRAIN_RATIO], seed=cfg.SEED)
    fit_df, val_df = train_df.randomSplit([cfg.FIT_RATIO, 1 - cfg.FIT_RATIO], seed=cfg.SEED)
    for d in (fit_df, val_df, test_df):
        d.cache()
    print(f"fit {fit_df.count()} | validation {val_df.count()} | test {test_df.count()}")

    print("\n=== 3. Correlation analysis (training split only) ===")
    A.correlation_report(fit_df, num)

    print("\n=== 4. PCA: keep the components that carry 85-90 % of the variance ===")
    ks, _, _ = A.pca_analysis(fit_df, num)
    k_values = sorted(set(ks.values()))

    print("\n=== 5. Leakage checks before modelling ===")
    checks = {}
    checks["label-correlation scan"] = A.leakage_scan(fit_df, num)
    checks["no train/test id overlap"] = A.overlap_report(fit_df, val_df, test_df)

    print("\n=== 6. Cross-validation (RMSE) for 4 model families ===")
    specs, results = get_specs(k_values), []
    for spec in specs:
        model, cv_rmse, params = cross_validate(spec, fit_df)
        results.append(dict(name=spec["name"], spec=spec, model=model, cv=cv_rmse, params=params))

    print("\n=== 7. Overfit / underfit diagnostics ===")
    base_val = A.diagnostics_table(results, fit_df, val_df, test_df)
    best = min(results, key=lambda r: r["val"]["rmse"])          # selection on VALIDATION only
    rf = next(r for r in results if r["name"] == "RandomForest (no PCA)")
    lr = next(r for r in results if r["name"] == "LinearReg + PCA")
    A.learning_curve(best["spec"], best["params"], fit_df, val_df, f"{best['name']}")
    if lr is not best:
        A.learning_curve(lr["spec"], lr["params"], fit_df, val_df, f"{lr['name']}")
    A.validation_curve_rf(rf["spec"], rf["params"], fit_df, val_df)
    checks["not underfit (beats mean baseline by >5%)"] = best["val"]["rmse"] < 0.95 * base_val
    checks["overfit gap acceptable (train-val R2 <= 0.25)"] = (best["train"]["r2"] - best["val"]["r2"]) <= 0.25

    print(f"\n=== 8. Leakage checks that need the trained model (best: {best['name']}) ===")
    checks["shuffled-label test"] = A.shuffled_label_test(best["spec"], best["params"], fit_df, test_df)
    A.leaky_feature_demo(rf["spec"], rf["params"], fit_df, test_df)
    checks["host-grouped split"], _ = A.grouped_host_test(best["spec"], best["params"], df, best["test"]["rmse"])

    print("\n=== 9. Final comparison (selection by validation RMSE, test only for the final score) ===")
    print(f"{'Model':<24} | {'CV RMSE':>8} | {'Val RMSE':>8} | {'Test RMSE':>9} | {'Test MAE':>8} | {'Test R2':>7} | Params")
    print("-" * 130)
    for r in results:
        print(f"{r['name']:<24} | {r['cv']:>8.2f} | {r['val']['rmse']:>8.2f} | {r['test']['rmse']:>9.2f} | "
              f"{r['test']['mae']:>8.2f} | {r['test']['r2']:>7.3f} | {r['params']}")
    print(f"\nBest model: {best['name']}  (test RMSE {best['test']['rmse']:.2f}, MAE {best['test']['mae']:.2f}, "
          f"R2 {best['test']['r2']:.3f}); mean-price baseline RMSE on validation: {base_val:.2f}")

    print("\nSample predictions (test set):")
    (best["model"].transform(test_df)
        .select("id", "neighbourhood", "room_type", "accommodates", F.col("price").alias("actual"),
                F.round("prediction", 2).alias("predicted"),
                F.round(F.abs(F.col("price") - F.col("prediction")), 2).alias("abs_error"))
        .show(10, truncate=False))
    A.print_importances(rf["model"], uses_pca=False)

    print("\n=== 10. Checklist ===")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'WARN'}] {name}")
    print(f"  Plots saved in {cfg.OUTPUT_DIR}")

    # ------------------------------------------------------------------ save artifacts
    print("\n=== 11. Saving model and preprocessing artifacts ===")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    model_dir = os.path.join(cfg.OUTPUT_DIR, "best_model")
    best["model"].write().overwrite().save(model_dir)
    print(f"  Full PipelineModel (preprocessing + regressor) -> {model_dir}")

    prep_dir = os.path.join(cfg.OUTPUT_DIR, "preprocessing_pipeline")
    PipelineModel(stages=best["model"].stages[:-1]).write().overwrite().save(prep_dir)
    print(f"  Preprocessing stages (all but regressor)       -> {prep_dir}")

    meta = {
        "model_name": best["name"],
        "kind": best["spec"]["kind"],
        "uses_pca": best["spec"]["pca"],
        "hyperparams": best["params"],
        "numeric_cols": cfg.NUMERIC_FEATURES,
        "categorical_cols": cfg.CATEGORICAL_COLS,
        "leaky_cols_excluded": cfg.LEAKY_COLS,
        "cv_rmse": best["cv"],
        "train": best["train"],
        "val": best["val"],
        "test": best["test"],
        "baseline_val_rmse": base_val,
        "verdict": best["verdict"],
    }
    meta_path = os.path.join(cfg.OUTPUT_DIR, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"  Metadata (params, metrics, features)           -> {meta_path}")

    print(f"\nAll artifacts saved in {cfg.OUTPUT_DIR}")
    spark.stop()


if __name__ == "__main__":
    main()