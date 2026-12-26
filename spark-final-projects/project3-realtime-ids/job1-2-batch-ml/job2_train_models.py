import json

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator,
)

TRAIN_PATH = "hdfs://ids-namenode:9000/user/ids/prepared/train"
EVAL_PATH = "hdfs://ids-namenode:9000/user/ids/prepared/eval"
MODEL_OUT_PATH = "hdfs://ids-namenode:9000/user/ids/models/best_ids_model"
PREP_OUT_PATH = "hdfs://ids-namenode:9000/user/ids/models/preprocessing_pipeline"
META_OUT_PATH = "hdfs://ids-namenode:9000/user/ids/models/model_metadata.json"


def evaluate_predictions(preds, model_name):
    mc_eval = lambda m: MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName=m
    ).evaluate(preds)

    auc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(preds)

    acc = mc_eval("accuracy")
    prec = mc_eval("weightedPrecision")
    rec = mc_eval("weightedRecall")
    f1 = mc_eval("f1")

    print(f"\n--- {model_name} ---")
    print(f"  Accuracy : {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    preds.groupBy("label").pivot("prediction", [0.0, 1.0]).count().fillna(0).orderBy("label").show()
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}


def param_map_to_dict(stage):
    """Serialize a Spark param map to a JSON-friendly dict (all values as strings)."""
    out = {}
    for k, v in stage.extractParamMap().items():
        out[k.name] = str(v)
    return out


def write_text_to_hdfs(spark, path, content):
    """Write a single text file to HDFS (no part-files)."""
    jvm = spark.sparkContext._jvm
    hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()
    path_obj = jvm.org.apache.hadoop.fs.Path(path)
    fs = path_obj.getFileSystem(hadoop_conf)
    out = fs.create(path_obj, True)
    out.write(bytearray(content.encode("utf-8")))
    out.close()


def main():
    spark = SparkSession.builder.appName("IDS-Job2-Train-Models").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    train_df = spark.read.parquet(TRAIN_PATH).cache()
    eval_df = spark.read.parquet(EVAL_PATH).cache()
    feature_cols = [c for c in train_df.columns if c != "label"]

    train_count = train_df.count()
    eval_count = eval_df.count()
    print(f"Train (50%): {train_count:,} | Eval (20%): {eval_count:,} | Features: {len(feature_cols)}")

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)

    candidates = [
        ("LogisticRegression", LogisticRegression(labelCol="label", featuresCol="features", maxIter=50, regParam=0.01)),
        ("DecisionTree", DecisionTreeClassifier(labelCol="label", featuresCol="features", maxDepth=10, seed=42)),
        ("RandomForest", RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=50, maxDepth=10, seed=42)),
    ]

    best_f1, best_name, best_model = -1.0, None, None
    results = {}
    for name, clf in candidates:
        print(f"\nTraining {name} ...")
        model = Pipeline(stages=[assembler, scaler, clf]).fit(train_df)
        metrics = evaluate_predictions(model.transform(eval_df), name)
        results[name] = metrics
        if metrics["f1"] > best_f1:
            best_f1, best_name, best_model = metrics["f1"], name, model

    # ------------------------------------------------------------------ save artifacts
    print(f"\n=== Best Model: {best_name} (F1 = {best_f1:.4f}) ===")

    best_model.write().overwrite().save(MODEL_OUT_PATH)
    print(f"  Full PipelineModel (assembler + scaler + classifier) -> {MODEL_OUT_PATH}")

    prep_model = PipelineModel(stages=best_model.stages[:-1])
    prep_model.write().overwrite().save(PREP_OUT_PATH)
    print(f"  Preprocessing stages (assembler + scaler)            -> {PREP_OUT_PATH}")

    meta = {
        "best_model": best_name,
        "best_f1": best_f1,
        "candidates": results,
        "feature_cols": feature_cols,
        "feature_count": len(feature_cols),
        "train_count": train_count,
        "eval_count": eval_count,
        "paths": {
            "train": TRAIN_PATH,
            "eval": EVAL_PATH,
            "model": MODEL_OUT_PATH,
            "preprocessing": PREP_OUT_PATH,
        },
        "best_hyperparams": param_map_to_dict(best_model.stages[-1]),
    }
    write_text_to_hdfs(spark, META_OUT_PATH, json.dumps(meta, indent=2, default=str))
    print(f"  Metadata (metrics, features, params)                 -> {META_OUT_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()