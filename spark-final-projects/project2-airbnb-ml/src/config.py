"""Configuration: paths, feature groups, cleaning bounds, hyperparameter grids, Spark session."""

from pyspark.sql import SparkSession

# ---- Dataset(s) -------------------------------------------------------------
# The assignment only requires airbnb-data.csv. Add the second file to compare.
DATASETS = {
    "airbnb-data.csv": "/workspace/data/airbnb-data.csv",
    "sf_airbnb_listings.csv": "/workspace/data/sf_airbnb_listings.csv",
}

# ---- Features ---------------------------------------------------------------
CATEGORICAL_COLS = ["neighbourhood", "room_type"]

NUMERIC_CANDIDATES = [
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
]

# ---- Outlier / validity bounds (applied identically to every dataset) -------
VALID_ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]
PRICE_MIN, PRICE_MAX = 10.0, 1000.0
MIN_NIGHTS_MAX = 365          # raw data contains minimum_nights = 100,000,000
LAT_RANGE = (37.6, 37.9)      # San Francisco
LON_RANGE = (-122.6, -122.3)

# ---- Split / reproducibility ------------------------------------------------
SEED = 42
TRAIN_RATIO, TEST_RATIO = 0.8, 0.2     # step 5
FIT_RATIO, VALID_RATIO = 0.8, 0.2      # step 6: validation carved out of the training set
NUM_FOLDS = 3                          # step 8

# ---- Parameter grids (step 7) ----------------------------------------------
LR_GRID = {"regParam": [0.0, 0.1, 1.0], "elasticNetParam": [0.0, 0.5, 1.0]}
DT_GRID = {"maxDepth": [5, 8, 12], "minInstancesPerNode": [1, 5, 10]}
RF_GRID = {"numTrees": [50, 100], "maxDepth": [8, 12], "minInstancesPerNode": [1, 3]}


def build_spark_session(app_name="Airbnb price estimation"):
    spark = SparkSession.builder.appName(app_name).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
