"""Pipelines (impute -> scale -> [PCA] -> one-hot -> assemble -> regressor), grids and CV."""

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, Imputer, OneHotEncoder, VectorAssembler, StandardScaler, PCA
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

import sf_config as cfg


def rmse_evaluator():
    return RegressionEvaluator(labelCol="price", predictionCol="prediction", metricName="rmse")


def build_pipeline(kind, params, use_pca, numeric_cols=None):
    """Return (pipeline, regressor, pca_stage). Every fitted step lives INSIDE the pipeline,
    so during CV the imputer/scaler/PCA are fitted on the training folds only (no leakage)."""
    num = numeric_cols or cfg.NUMERIC_FEATURES
    cat = cfg.CATEGORICAL_COLS

    imputer = Imputer(strategy="mean", inputCols=[f"{c}_dbl" for c in num], outputCols=[f"{c}_imp" for c in num])
    num_asm = VectorAssembler(inputCols=[f"{c}_imp" for c in num], outputCol="num_vec", handleInvalid="error")
    scaler = StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True)
    stages, num_out, pca = [imputer, num_asm, scaler], "num_scaled", None
    if use_pca:
        pca = PCA(k=int(params.get("k", 10)), inputCol="num_scaled", outputCol="num_pca")
        stages.append(pca)
        num_out = "num_pca"

    indexer = StringIndexer(inputCols=cat, outputCols=[f"{c}_idx" for c in cat], handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in cat], outputCols=[f"{c}_ohe" for c in cat],
                            handleInvalid="keep")
    final = VectorAssembler(inputCols=[num_out] + [f"{c}_ohe" for c in cat], outputCol="features",
                            handleInvalid="error")

    if kind == "lr":
        reg = LinearRegression(featuresCol="features", labelCol="price", maxIter=200,
                               regParam=params.get("regParam", 0.0),
                               elasticNetParam=params.get("elasticNetParam", 0.0))
    else:
        reg = RandomForestRegressor(featuresCol="features", labelCol="price", seed=cfg.SEED,
                                    numTrees=int(params.get("numTrees", 100)),
                                    maxDepth=int(params.get("maxDepth", 10)),
                                    minInstancesPerNode=int(params.get("minInstancesPerNode", 3)))
    return Pipeline(stages=stages + [indexer, encoder, final, reg]), reg, pca


def get_specs(k_values):
    q = cfg.QUICK
    rf_grid = {"numTrees": [20] if q else [100], "maxDepth": [6, 10] if q else [8, 12],
               "minInstancesPerNode": [3] if q else [3, 5]}
    lr_grid = {"regParam": [0.0, 0.1, 1.0], "elasticNetParam": [0.0, 1.0]}
    return [
        dict(name="LinearReg (no PCA)", kind="lr", pca=False, grid=dict(lr_grid)),
        dict(name="LinearReg + PCA",    kind="lr", pca=True,  grid={**lr_grid, "k": list(k_values)}),
        dict(name="RandomForest (no PCA)", kind="rf", pca=False, grid=dict(rf_grid)),
        dict(name="RandomForest + PCA", kind="rf", pca=True,  grid={**rf_grid, "k": list(k_values)}),
    ]


def cross_validate(spec, fit_df):
    pipe, reg, pca = build_pipeline(spec["kind"], {}, spec["pca"])
    builder = ParamGridBuilder()
    for name, values in spec["grid"].items():
        builder.addGrid((pca if name == "k" else reg).getParam(name), values)
    grid = builder.build()
    cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=rmse_evaluator(),
                        numFolds=cfg.NUM_FOLDS, parallelism=2, seed=cfg.SEED)
    print(f"\n--- {spec['name']}: {len(grid)} combinations x {cfg.NUM_FOLDS} folds ---")
    model = cv.fit(fit_df)
    ranked = sorted(zip(grid, model.avgMetrics), key=lambda x: x[1])
    for p, m in ranked[:5]:
        print("  " + ", ".join(f"{k.name}={v}" for k, v in p.items()) + f" -> CV RMSE = {m:.3f}")
    idx = int(np.argmin(model.avgMetrics))
    params = {p.name: v for p, v in grid[idx].items()}
    print(f"  best: {params}")
    return model.bestModel, float(model.avgMetrics[idx]), params


def refit(spec, params, df, numeric_cols=None):
    """Fit a fresh pipeline with fixed hyperparameters (used by the diagnostics)."""
    return build_pipeline(spec["kind"], params, spec["pca"], numeric_cols)[0].fit(df)
