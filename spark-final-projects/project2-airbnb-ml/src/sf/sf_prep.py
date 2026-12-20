"""Loading and cleaning of sf_airbnb_listings.csv."""

from pyspark.sql import functions as F
import sf_config as cfg


def _num(c):   return F.expr(f"try_cast(`{c}` as double)")
def _money(c): return F.expr(f"try_cast(regexp_replace(`{c}`, '[$, ]', '') as double)")
def _pct(c):   return F.expr(f"try_cast(regexp_replace(`{c}`, '[% ]', '') as double)")
def _long(c):  return F.expr(f"try_cast(try_cast(`{c}` as double) as bigint)")
def _flag(c):  return F.when(F.col(c) == "t", 1.0).when(F.col(c) == "f", 0.0)


def load_raw(spark, path):
    """Everything is read as string: malformed rows cannot corrupt column types."""
    return (spark.read.option("header", True).option("inferSchema", False)
            .option("multiLine", True).option("quote", '"').option("escape", '"').csv(path))


def clean(raw):
    df = raw
    for c in df.columns:                      # 'number of reviews' -> 'number_of_reviews'
        if c.strip().replace(" ", "_") != c:
            df = df.withColumnRenamed(c, c.strip().replace(" ", "_"))

    df = (df.withColumn("host_key", _long("host_id")).withColumn("id_num", _long("id"))
            .filter(F.col("host_key").isNotNull() & F.col("id_num").isNotNull())
            # assignment: concatenate (host_id, id) -> id ; host_key only serves the leakage tests
            .withColumn("id", F.concat_ws("_", F.col("host_key").cast("string"), F.col("id_num").cast("string")))
            .withColumn("host_key", F.col("host_key").cast("string"))
            .drop("id_num", "host_id", "neighbourhood_group_cleansed"))

    for c in cfg.PLAIN_NUMERIC:
        df = df.withColumn(c, _num(c))
    for c in cfg.MONEY_COLS + ["price"] + cfg.LEAKY_COLS:
        df = df.withColumn(c, _money(c))
    for c in cfg.PCT_COLS:
        df = df.withColumn(c, _pct(c))
    for c in cfg.FLAG_COLS:
        df = df.withColumn(c, _flag(c))
    df = df.withColumn("amenities_count",
                       F.when(F.col("amenities").isNotNull(), F.size(F.split("amenities", ",")).cast("double")))
    df = df.withColumn("number_of_reviews", F.expr("try_cast(number_of_reviews as int)"))

    for c, hi in cfg.CLIP.items():            # F.least would turn NULL into hi, so use when/otherwise
        df = df.withColumn(c, F.when(F.col(c) > hi, F.lit(float(hi))).otherwise(F.col(c)))

    df = df.filter(
        F.col("neighbourhood").isNotNull() & (F.trim(F.col("neighbourhood")) != "") &
        F.col("room_type").isin(cfg.VALID_ROOM_TYPES) &
        F.col("price").between(cfg.PRICE_MIN, cfg.PRICE_MAX) &
        F.col("minimum_nights").between(1, cfg.MIN_NIGHTS_MAX) &
        F.col("latitude").between(*cfg.LAT_RANGE) & F.col("longitude").between(*cfg.LON_RANGE)
    ).dropDuplicates(["id"])

    df = df.fillna("unknown", subset=[c for c in cfg.CATEGORICAL_COLS if c not in ("neighbourhood", "room_type")])

    keep = (["id", "host_key"] + cfg.CATEGORICAL_COLS + cfg.NUMERIC_FEATURES + cfg.LEAKY_COLS + ["price"])
    df = df.select(*dict.fromkeys(keep))
    for c in cfg.NUMERIC_FEATURES + cfg.LEAKY_COLS:    # Double copies for the Imputer
        df = df.withColumn(f"{c}_dbl", F.col(c).cast("double"))
    return df


def load_and_clean(spark, path):
    raw = load_raw(spark, path)
    n_raw = raw.count()
    df = clean(raw).cache()
    n = df.count()
    print(f"Raw rows: {n_raw} -> clean rows: {n} (removed {n_raw - n})")
    return df
