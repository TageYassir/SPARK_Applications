"""Candidate regressors (linear baseline + tree models) and their parameter grids (step 7)."""

from pyspark.ml.regression import (
    LinearRegression, DecisionTreeRegressor, RandomForestRegressor,
)
from pyspark.ml.tuning import ParamGridBuilder

import config


def _grid(estimator, spec: dict):
    builder = ParamGridBuilder()
    for name, values in spec.items():
        builder.addGrid(estimator.getParam(name), values)
    return builder.build()


def get_models():
    """Return a list of (name, estimator, needs_scaling, param_grid)."""
    kw = dict(featuresCol="features", labelCol="price")
    lr = LinearRegression(maxIter=100, **kw)
    dt = DecisionTreeRegressor(seed=config.SEED, **kw)
    rf = RandomForestRegressor(seed=config.SEED, **kw)
    return [
        ("LinearRegression", lr, True, _grid(lr, config.LR_GRID)),
        ("DecisionTree", dt, False, _grid(dt, config.DT_GRID)),
        ("RandomForest", rf, False, _grid(rf, config.RF_GRID)),
    ]
