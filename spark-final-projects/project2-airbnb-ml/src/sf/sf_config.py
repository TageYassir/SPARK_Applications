"""Configuration for the SF Airbnb PCA project."""

import os
from pyspark.sql import SparkSession

DATA_PATH = os.environ.get("SF_DATA", "/workspace/data/sf_airbnb_listings.csv")
OUTPUT_DIR = os.environ.get("SF_OUT", "/workspace/output")
QUICK = os.environ.get("SF_QUICK", "0") == "1"      # SF_QUICK=1 -> small grids (smoke test)
SAMPLE = float(os.environ.get("SF_SAMPLE", "1.0"))  # e.g. 0.3 -> use 30 % of the rows (smoke test)

SEED = 42
TRAIN_RATIO = 0.8          # train / test
FIT_RATIO = 0.8            # fit / validation, carved out of the training set
NUM_FOLDS = 2 if QUICK else 3
PCA_TARGETS = (0.85, 0.90)  # cumulative explained variance to keep

CATEGORICAL_COLS = ["neighbourhood", "room_type", "property_type", "bed_type", "cancellation_policy"]
VALID_ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]

# ---- numeric features (all known BEFORE the listing is priced -> no leakage) ----
PLAIN_NUMERIC = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "guests_included",
    "minimum_nights", "maximum_nights", "minimum_nights_avg_ntm", "maximum_nights_avg_ntm",
    "availability_30", "availability_60", "availability_90", "availability_365",
    "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
    "review_scores_value",
    "calculated_host_listings_count", "calculated_host_listings_count_entire_homes",
    "calculated_host_listings_count_private_rooms", "calculated_host_listings_count_shared_rooms",
    "host_listings_count",
]
MONEY_COLS = ["cleaning_fee", "security_deposit", "extra_people"]
PCT_COLS = ["host_response_rate"]
FLAG_COLS = ["host_is_superhost", "instant_bookable", "host_identity_verified",
             "is_location_exact", "require_guest_phone_verification"]
ENGINEERED = ["amenities_count"]
NUMERIC_FEATURES = PLAIN_NUMERIC + MONEY_COLS + PCT_COLS + FLAG_COLS + ENGINEERED

# Columns derived from the target (weekly/monthly price are discounts on price): LEAKAGE.
LEAKY_COLS = ["weekly_price", "monthly_price"]

# Rule-based clipping of absurd values (fixed constants, not learned from data)
CLIP = {
    "accommodates": 16, "bathrooms": 8, "bedrooms": 10, "beds": 16, "guests_included": 16,
    "maximum_nights": 1125, "maximum_nights_avg_ntm": 1125, "minimum_nights_avg_ntm": 365,
    "cleaning_fee": 500, "security_deposit": 5000, "extra_people": 100,
    "calculated_host_listings_count": 100, "calculated_host_listings_count_entire_homes": 100,
    "calculated_host_listings_count_private_rooms": 100, "calculated_host_listings_count_shared_rooms": 100,
    "host_listings_count": 100,
}

# ---- cleaning bounds ----
PRICE_MIN, PRICE_MAX = 10.0, 1000.0
MIN_NIGHTS_MAX = 365
LAT_RANGE, LON_RANGE = (37.6, 37.9), (-122.6, -122.3)


def build_spark_session(app_name="SF Airbnb - PCA + diagnostics"):
    spark = (SparkSession.builder.appName(app_name)
             .config("spark.sql.shuffle.partitions", "16").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark
