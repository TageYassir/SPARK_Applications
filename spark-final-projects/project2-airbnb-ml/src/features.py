"""Steps 3 & 4: transformers/estimators assembled in a Pipeline."""

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, Imputer, OneHotEncoder, VectorAssembler, StandardScaler

import config


def present_numeric_cols(df_columns):
    return [c for c in config.NUMERIC_CANDIDATES if c in df_columns]


def build_pipeline(df_columns, regressor, scale: bool = False) -> Pipeline:
    """indexer -> imputer(mean) -> one-hot -> assembler -> [scaler] -> regressor.

    The scaler is only useful for linear models; tree models are scale-invariant.
    """
    num = present_numeric_cols(df_columns)
    cat = config.CATEGORICAL_COLS

    indexer = StringIndexer(inputCols=cat, outputCols=[f"{c}_idx" for c in cat],
                            handleInvalid="keep")
    imputer = Imputer(strategy="mean", inputCols=[f"{c}_dbl" for c in num],
                      outputCols=[f"{c}_imp" for c in num])
    encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in cat],
                            outputCols=[f"{c}_ohe" for c in cat], handleInvalid="keep")
    assembler = VectorAssembler(
        inputCols=[f"{c}_ohe" for c in cat] + [f"{c}_imp" for c in num],
        outputCol="raw_features" if scale else "features",
        handleInvalid="error",
    )
    stages = [indexer, imputer, encoder, assembler]
    if scale:
        stages.append(StandardScaler(inputCol="raw_features", outputCol="features",
                                     withStd=True, withMean=True))
    stages.append(regressor)
    return Pipeline(stages=stages)
