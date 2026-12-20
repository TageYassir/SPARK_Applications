"""Steps 1 (loading + EDA) and 2 (cleaning / schema preparation)."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

import config


def _try_double(col_name: str):
    """Safe cast: non-numeric text becomes NULL instead of crashing (works with ANSI mode)."""
    return F.expr(f"try_cast(`{col_name}` as double)")


# ---- Step 1: loading & EDA --------------------------------------------------
def load_raw(spark, path: str) -> DataFrame:
    """Read everything as strings (no inferSchema) so malformed rows cannot corrupt types."""
    return (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .csv(path)
    )


def normalize_column_names(df: DataFrame) -> DataFrame:
    for c in df.columns:
        new = c.strip().replace(" ", "_")
        if new != c:
            df = df.withColumnRenamed(c, new)
    return df


def cast_for_eda(df: DataFrame) -> DataFrame:
    """Typed view of the raw data used for the exploratory analysis."""
    for c in config.NUMERIC_CANDIDATES:
        if c in df.columns:
            df = df.withColumn(c, _try_double(c))
    return df.withColumn("price", F.expr("try_cast(regexp_replace(price, '[$, ]', '') as double)"))


def run_eda(df: DataFrame) -> None:
    print(f"Nombre total de lignes brutes : {df.count()} | Colonnes : {len(df.columns)}")
    key_cols = [c for c in ["id", "neighbourhood", "room_type", "price",
                            "minimum_nights", "number_of_reviews"] if c in df.columns]
    print("Aperçu des colonnes clés :")
    df.select(key_cols).show(5, truncate=20)

    stat_cols = [c for c in ["price", "minimum_nights", "number_of_reviews",
                             "reviews_per_month", "availability_365"] if c in df.columns]
    print("Statistiques descriptives des variables clés :")
    df.select(stat_cols).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max").show()

    print("Valeurs nulles par colonne clé :")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in key_cols]).show()

    print("Répartition par type de logement :")
    df.groupBy("room_type").count().orderBy(F.desc("count")).show(10, truncate=30)

    print("Prix moyen / médian par type de logement (valeurs brutes, outliers inclus) :")
    (df.groupBy("room_type")
       .agg(F.round(F.avg("price"), 1).alias("prix_moyen"),
            F.expr("percentile_approx(price, 0.5)").alias("prix_median"))
       .orderBy(F.desc("prix_moyen")).show(10, truncate=30))


# ---- Step 2: cleaning -------------------------------------------------------
def clean_data(df: DataFrame) -> DataFrame:
    """Assignment rules + outlier/validity filters, identical for every dataset."""
    long_str = lambda c: F.expr(f"try_cast(try_cast(`{c}` as double) as bigint)")

    df = (
        df
        # numeric ids (a text/date value here means a shifted, corrupted row)
        .withColumn("host_id_num", long_str("host_id"))
        .withColumn("id_num", long_str("id"))
        .filter(F.col("host_id_num").isNotNull() & F.col("id_num").isNotNull())
        # Concatenate (host_id, id) -> id
        .withColumn("id", F.concat_ws("_", F.col("host_id_num").cast("string"),
                                      F.col("id_num").cast("string")))
        .drop("host_id_num", "id_num")
        # Types
        .withColumn("number_of_reviews", F.expr("try_cast(try_cast(number_of_reviews as double) as int)"))
        .withColumn("reviews_per_month", _try_double("reviews_per_month"))
        # price -> double (label)
        .withColumn("price", F.expr("try_cast(regexp_replace(price, '[$, ]', '') as double)"))
        # Drop unused columns
        .drop("host_id", "neighbourhood_group")
    )

    for c in config.NUMERIC_CANDIDATES:
        if c in df.columns and c not in ("number_of_reviews", "reviews_per_month"):
            df = df.withColumn(c, _try_double(c))

    # Null / invalid neighbourhood & room_type are removed (assignment) + sanity bounds
    cond = (
        F.col("neighbourhood").isNotNull() & (F.trim(F.col("neighbourhood")) != "") &
        F.col("room_type").isin(config.VALID_ROOM_TYPES) &
        F.col("price").between(config.PRICE_MIN, config.PRICE_MAX) &
        F.col("minimum_nights").between(1, config.MIN_NIGHTS_MAX)
    )
    if "latitude" in df.columns:
        cond = cond & F.col("latitude").between(*config.LAT_RANGE)
    if "longitude" in df.columns:
        cond = cond & F.col("longitude").between(*config.LON_RANGE)
    df = df.filter(cond).dropDuplicates(["id"])

    # Double copies for the Imputer (it needs Double columns)
    for c in config.NUMERIC_CANDIDATES:
        if c in df.columns:
            df = df.withColumn(f"{c}_dbl", F.col(c).cast("double"))
    return df


def load_and_clean(spark, path: str, dataset_name: str):
    print(f"\n================ [{dataset_name}] ================")
    print("=== 1. Chargement & EDA ===")
    raw_df = normalize_column_names(load_raw(spark, path))
    raw_count = raw_df.count()
    run_eda(cast_for_eda(raw_df))

    print("=== 2. Nettoyage & préparation du schéma ===")
    df = clean_data(raw_df).cache()
    clean_count = df.count()
    print(f"Lignes brutes : {raw_count} -> Lignes après nettoyage : {clean_count} "
          f"(supprimées : {raw_count - clean_count})")
    print("Schéma final :")
    df.printSchema()
    return df, raw_count, clean_count
