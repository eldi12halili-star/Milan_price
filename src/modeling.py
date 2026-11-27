"""Feature engineering and models for price drivers (notebook 03) and the pricing tool (notebook 05).

We model log(price): price effects are multiplicative ("+12%"), and log removes the long right tail.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

AMENITY_FEATURES = [
    "has_air_conditioning", "has_washer", "has_dishwasher", "has_dedicated_workspace",
    "has_self_check_in", "has_free_parking", "has_elevator", "has_balcony_terrace",
    "has_coffee_maker", "has_tv", "has_pets_allowed", "has_gym", "has_pool",
]
NUMERIC_FEATURES = [
    "accommodates", "bedrooms", "bathrooms", "beds", "dist_duomo_km", "latitude", "longitude",
    "review_score", "log_reviews", "reviews_ltm", "minimum_nights", "log_host_listings",
    "host_years", "superhost", "n_amenities", "has_cin",
] + AMENITY_FEATURES
CATEGORICAL_FEATURES = ["room_type", "neighbourhood"]
TARGET = "log_price"

# Plain-language names for charts and the report
LABELS = {
    "accommodates": "Guests (per extra guest)", "bedrooms": "Bedrooms (per extra bedroom)",
    "bathrooms": "Bathrooms (per extra bathroom)", "beds": "Beds (per extra bed)",
    "dist_duomo_km": "Distance to Duomo (per km)", "latitude": "Latitude", "longitude": "Longitude",
    "review_score": "Review score (per +0.1 star)", "log_reviews": "Number of reviews (x2)",
    "reviews_ltm": "Reviews in last 12 months", "minimum_nights": "Minimum nights (per extra night)",
    "log_host_listings": "Host portfolio size (x2 listings)", "host_years": "Years as host",
    "superhost": "Superhost", "n_amenities": "Number of amenities (per +10)", "has_cin": "Shows CIN",
    "room_type": "Room type", "neighbourhood": "Neighbourhood",
    "has_air_conditioning": "Air conditioning", "has_washer": "Washer", "has_dishwasher": "Dishwasher",
    "has_dedicated_workspace": "Dedicated workspace", "has_self_check_in": "Self check-in",
    "has_free_parking": "Free parking", "has_elevator": "Elevator", "has_balcony_terrace": "Balcony / terrace",
    "has_coffee_maker": "Coffee maker", "has_tv": "TV", "has_pets_allowed": "Pets allowed",
    "has_gym": "Gym", "has_pool": "Pool",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features to a cleaned listings frame (see cleaning.clean_listings)."""
    X = df.copy()
    X["log_price"] = np.log(X["price_eur"])
    X["log_reviews"] = np.log2(1 + X["number_of_reviews"])
    X["log_host_listings"] = np.log2(X["host_listings"].clip(lower=1))
    X["has_cin"] = (X["license_status"] == "CIN").astype("int8")
    X["room_type"] = X["room_type"].astype("category")
    X["neighbourhood"] = X["neighbourhood"].astype("category")
    return X


def make_hgb(loss: str = "squared_error", quantile: float | None = None, seed: int = 42):
    """Light gradient-boosting model. Handles missing values and categorical columns natively."""
    kw = dict(loss=loss, max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
              l2_regularization=1.0, categorical_features="from_dtype", random_state=seed,
              early_stopping=True, validation_fraction=0.1, n_iter_no_change=30)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Simple benchmark: median price of the same neighbourhood x room type in the training set
    (falling back to room type, then the city median)."""
    m1 = train.groupby(["neighbourhood", "room_type"], observed=True)["price_eur"].median()
    m2 = train.groupby("room_type", observed=True)["price_eur"].median()
    keys = pd.MultiIndex.from_arrays([test["neighbourhood"], test["room_type"]])
    pred = pd.Series(m1.reindex(keys).values, index=test.index)
    pred = pred.fillna(test["room_type"].map(m2).astype(float)).fillna(train["price_eur"].median())
    return pred.values


# --- Pricing tool (notebook 05 + dashboard) -----------------------------------
# Only features a host can type into the dashboard. Location enters through the neighbourhood.
APP_NUMERIC = ["accommodates", "bedrooms", "bathrooms", "beds", "review_score", "log_reviews",
               "minimum_nights", "superhost", "n_amenities"] + AMENITY_FEATURES
APP_CATEGORICAL = ["neighbourhood", "room_type"]
APP_FEATURES = APP_NUMERIC + APP_CATEGORICAL
QUANTILES = {"low": 0.15, "high": 0.85}  # fair range = 15th-85th percentile of similar listings


def to_app_frame(rows: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Order columns and set categorical levels exactly as in training (needed at predict time)."""
    X = rows[APP_FEATURES].copy()
    for c, levels in categories.items():
        X[c] = pd.Categorical(X[c].astype(str), categories=levels)
    for c in APP_NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
    return X


def predict_range(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Fair nightly price (median) and range (P15-P85) in EUR for one or more listings."""
    X = to_app_frame(rows, bundle["categories"])
    out = pd.DataFrame(index=rows.index)
    for name, model in bundle["models"].items():
        out[name] = np.exp(model.predict(X))
    out["low"] = np.minimum(out["low"], out["fair"])
    out["high"] = np.maximum(out["high"], out["fair"])
    return out.round(0)
