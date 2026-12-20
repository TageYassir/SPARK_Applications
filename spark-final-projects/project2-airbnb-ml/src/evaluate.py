"""Step 9: metrics, sample predictions, feature importances."""

from pyspark.sql import functions as F
from pyspark.ml.evaluation import RegressionEvaluator


def compute_metrics(predictions):
    out = {}
    for m in ("rmse", "mae", "r2"):
        out[m] = RegressionEvaluator(labelCol="price", predictionCol="prediction",
                                     metricName=m).evaluate(predictions)
    return out


def show_sample_predictions(predictions, n: int = 10) -> None:
    print("\nExemples de prédictions (Prix réel vs Prix prédit) :")
    (predictions.select(
        "id", "neighbourhood", "room_type",
        F.col("price").alias("prix_reel"),
        F.round("prediction", 2).alias("prix_predit"),
        F.round(F.abs(F.col("price") - F.col("prediction")), 2).alias("erreur_absolue"))
     .show(n, truncate=False))


def print_feature_importances(best_model, predictions, top: int = 10) -> None:
    reg = best_model.stages[-1]
    if not hasattr(reg, "featureImportances"):
        return
    names = {}
    try:
        attrs = predictions.schema["features"].metadata["ml_attr"]["attrs"]
        for group in attrs.values():
            for a in group:
                names[a["idx"]] = a["name"]
    except KeyError:
        pass
    imps = reg.featureImportances.toArray()
    print(f"\nTop {top} variables les plus importantes :")
    for i in sorted(range(len(imps)), key=lambda k: -imps[k])[:top]:
        print(f"  {names.get(i, f'feature_{i}'):<45} {imps[i]:.4f}")
