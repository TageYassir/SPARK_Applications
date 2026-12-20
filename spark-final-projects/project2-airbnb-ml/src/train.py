"""Steps 5, 6, 7, 8: splits, cross-validation, model selection."""

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator

import config
from features import build_pipeline


def split_data(df):
    """Step 5: train/test (80/20). Step 6: validation set carved out of the training set."""
    train_df, test_df = df.randomSplit([config.TRAIN_RATIO, config.TEST_RATIO], seed=config.SEED)
    fit_df, val_df = train_df.randomSplit([config.FIT_RATIO, config.VALID_RATIO], seed=config.SEED)
    for d in (fit_df, val_df, test_df):
        d.cache()
    return fit_df, val_df, test_df


def rmse_evaluator():
    return RegressionEvaluator(labelCol="price", predictionCol="prediction", metricName="rmse")


def train_model(name, estimator, scale, grid, fit_df, df_columns):
    """Cross-validate (RMSE) one model family on the fit split and return the best pipeline."""
    pipeline = build_pipeline(df_columns, estimator, scale=scale)
    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=grid,
        evaluator=rmse_evaluator(),
        numFolds=config.NUM_FOLDS,
        parallelism=2,
        seed=config.SEED,
    )
    print(f"\n--- {name}: {len(grid)} combinaisons x {config.NUM_FOLDS} folds ---")
    cv_model = cv.fit(fit_df)

    print("Résultats de la grille (RMSE moyen en validation croisée) :")
    for params, metric in sorted(zip(grid, cv_model.avgMetrics), key=lambda x: x[1]):
        desc = ", ".join(f"{p.name}={v}" for p, v in params.items())
        print(f"  [{desc}] -> CV RMSE = {metric:.4f}")

    best = cv_model.bestModel
    best_reg = best.stages[-1]
    best_params = {p.name: best_reg.getOrDefault(p.name) for p in grid[0].keys()}
    print(f"Meilleurs paramètres {name} : {best_params}")
    return best, min(cv_model.avgMetrics), best_params
