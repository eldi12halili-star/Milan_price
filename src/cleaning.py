"""Cleaning functions for Inside Airbnb listings files.

Memory note: a Milan listings file has ~25k rows x 90 columns (~200 MB in pandas when
fully loaded). We read only the columns we need with `usecols`.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from . import config as C

LISTING_COLS = [
    "id", "host_id", "host_since", "hosts_time_as_host_years", "hosts_time_as_host_months", "host_is_superhost", "host_listings_count",
    "calculated_host_listings_count", "host_identity_verified", "host_response_rate",
    "neighbourhood_cleansed", "latitude", "longitude", "property_type", "room_type",
    "accommodates", "bathrooms", "bathrooms_text", "bedrooms", "beds", "amenities",
    "price", "minimum_nights", "maximum_nights", "availability_365",
    "number_of_reviews", "number_of_reviews_ltm", "first_review", "last_review",
    "review_scores_rating", "review_scores_location", "review_scores_cleanliness",
    "review_scores_value", "reviews_per_month", "license", "instant_bookable",
    "estimated_occupancy_l365d", "estimated_revenue_l365d",
]

# Amenities a host can realistically add or advertise. Matched case-insensitively
# as substrings of the amenity strings (e.g. "Fast wifi - 92 Mbps" -> wifi).
AMENITIES = {
    "air_conditioning": r"air conditioning|central air",
    "washer": r"^washer|free washer|washer –|washer -",
    "dishwasher": r"dishwasher",
    "dedicated_workspace": r"dedicated workspace",
    "self_check_in": r"self check-in|lockbox|smart lock|keypad",
    "free_parking": r"free parking|free street parking",
    "elevator": r"elevator",
    "balcony_terrace": r"balcony|patio|terrace",
    "coffee_maker": r"coffee|espresso|nespresso",
    "fast_wifi": r"fast wifi",
    "tv": r"^tv|hdtv",
    "pets_allowed": r"pets allowed",
    "gym": r"gym",
    "pool": r"pool",
}

# CIN (Codice Identificativo Nazionale): "IT" + 6-digit ISTAT municipality code
# (015146 = Milan) + type letter + 8-9 alphanumerics. 18 characters in total.
CIN_PATTERN = re.compile(r"^IT\d{6}[A-Z][0-9A-Z]{9}$")


def parse_price(s: pd.Series) -> pd.Series:
    """'$1,234.00' -> 1234.0. The '$' is cosmetic: Inside Airbnb Milan prices are EUR
    (the raw price quote JSON in the listings file says "currency": "EUR")."""
    return pd.to_numeric(s.astype("string").str.replace(r"[$,€\s]", "", regex=True), errors="coerce")


def classify_license(s: pd.Series) -> pd.Series:
    """Return one of: 'CIN', 'CIN applied', 'Exempt', 'Other text', 'Missing'."""
    raw = s.astype("string").str.strip()
    up = raw.str.upper().str.replace(r"\s", "", regex=True)
    out = pd.Series("Other text", index=s.index, dtype="object")
    out[raw.isna() | (raw == "")] = "Missing"
    out[up.str.match(CIN_PATTERN).fillna(False)] = "CIN"
    out[raw.str.contains("applied", case=False, na=False)] = "CIN applied"
    out[raw.str.contains("exempt", case=False, na=False)] = "Exempt"
    return out


def haversine_km(lat, lon, lat0=C.DUOMO_LAT, lon0=C.DUOMO_LON):
    lat, lon = np.radians(lat), np.radians(lon)
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def estimate_occupancy_nights(reviews_ltm: pd.Series, min_nights: pd.Series) -> pd.Series:
    """Estimated booked nights in the last 12 months.

    nights = reviews in last 12 months / review rate (50%) x stay length, where
    stay length = max(3 nights, minimum nights). Capped at 70% of the year (255 nights).
    We use reviews in the last 12 months (= recent reviews per month x 12) rather than the
    lifetime `reviews_per_month`, which would credit old, inactive listings.
    """
    stay = np.maximum(C.AVG_STAY_NIGHTS, min_nights.fillna(C.AVG_STAY_NIGHTS))
    nights = reviews_ltm.fillna(0) / C.REVIEW_RATE * stay
    return nights.clip(upper=C.MAX_NIGHTS)


def parse_bathrooms(df: pd.DataFrame) -> pd.Series:
    num = pd.to_numeric(df["bathrooms"], errors="coerce")
    txt = df["bathrooms_text"].astype("string").str.lower()
    from_text = pd.to_numeric(txt.str.extract(r"([\d.]+)")[0], errors="coerce")
    from_text = from_text.mask(txt.str.contains("half", na=False) & from_text.isna(), 0.5)
    return num.fillna(from_text)


def amenity_flags(amenities: pd.Series) -> pd.DataFrame:
    lists = amenities.fillna("[]").map(lambda x: [a.lower() for a in json.loads(x)])
    out = {"n_amenities": lists.map(len)}
    for name, pattern in AMENITIES.items():
        rx = re.compile(pattern)
        out[f"has_{name}"] = lists.map(lambda lst: any(rx.search(a) for a in lst)).astype("int8")
    return pd.DataFrame(out, index=amenities.index)


def load_listings(snapshot: str = C.MAIN_SNAPSHOT, cols: list[str] | None = None) -> pd.DataFrame:
    path = C.RAW / snapshot / "listings.csv.gz"
    wanted = set(cols or LISTING_COLS)
    return pd.read_csv(path, usecols=lambda c: c in wanted, low_memory=False)


def clean_listings(df: pd.DataFrame, snapshot: str = C.MAIN_SNAPSHOT) -> pd.DataFrame:
    """Full cleaning of one snapshot. Returns one row per listing with flags, not filters,
    so every later step can see what was excluded and why."""
    out = pd.DataFrame(index=df.index)
    out["id"] = df["id"].astype("int64")
    out["host_id"] = df["host_id"].astype("int64")
    out["neighbourhood"] = df["neighbourhood_cleansed"].str.title()
    out["latitude"], out["longitude"] = df["latitude"], df["longitude"]
    out["dist_duomo_km"] = haversine_km(df["latitude"], df["longitude"]).round(3)
    out["room_type"] = df["room_type"]
    out["property_type"] = df["property_type"]
    out["accommodates"] = df["accommodates"]
    out["bedrooms"] = df["bedrooms"]
    out["beds"] = df["beds"]
    out["bathrooms"] = parse_bathrooms(df)
    out["price_eur"] = parse_price(df["price"])
    out["minimum_nights"] = df["minimum_nights"]
    out["availability_365"] = df["availability_365"]
    out["number_of_reviews"] = df["number_of_reviews"]
    out["reviews_ltm"] = df["number_of_reviews_ltm"]
    out["review_score"] = df["review_scores_rating"]
    out["review_score_location"] = df["review_scores_location"]
    out["review_score_cleanliness"] = df["review_scores_cleanliness"]
    out["superhost"] = (df["host_is_superhost"] == "t").astype("int8")
    out["identity_verified"] = (df["host_identity_verified"] == "t").astype("int8")
    out["instant_bookable"] = df["instant_bookable"].map({"t": 1, "f": 0})  # empty in 2026 files
    if "hosts_time_as_host_years" in df:  # 2026 files: host_since was replaced by this column
        out["host_years"] = (pd.to_numeric(df["hosts_time_as_host_years"], errors="coerce")
                             + pd.to_numeric(df["hosts_time_as_host_months"], errors="coerce").fillna(0) / 12).round(2)
    else:
        snap = pd.Timestamp(snapshot)
        out["host_years"] = ((snap - pd.to_datetime(df["host_since"])).dt.days / 365.25).round(2)
    out["first_review"] = pd.to_datetime(df["first_review"])
    out["last_review"] = pd.to_datetime(df["last_review"])
    out["host_listings"] = df["calculated_host_listings_count"]
    out["host_type"] = pd.cut(
        out["host_listings"], [0, 1, 4, 10, np.inf],
        labels=["Single listing", "2-4 listings", "5-10 listings", "11+ listings"],
    ).astype("string")
    out["license_status"] = classify_license(df["license"])
    out = out.join(amenity_flags(df["amenities"]))

    # --- flags ------------------------------------------------------------
    out["is_midterm"] = (out["minimum_nights"] >= C.MIDTERM_MIN_NIGHTS).astype("int8")
    out["has_price"] = out["price_eur"].notna().astype("int8")
    out["price_outlier"] = (
        out["price_eur"].notna()
        & ~out["price_eur"].between(C.PRICE_MIN_EUR, C.PRICE_MAX_EUR)
    ).astype("int8")
    # Active = bookable today (has a price) and at least one review in the last 12 months.
    out["is_active"] = ((out["has_price"] == 1) & (out["reviews_ltm"] > 0)).astype("int8")

    # --- occupancy & revenue estimates ------------------------------------
    out["occ_nights"] = estimate_occupancy_nights(out["reviews_ltm"], out["minimum_nights"]).round(1)
    out["occ_rate"] = (out["occ_nights"] / 365).round(4)
    out["revenue_eur"] = (out["occ_nights"] * out["price_eur"]).round(0)
    out["ia_occupancy_nights"] = df["estimated_occupancy_l365d"]  # Inside Airbnb's own estimate, for cross-check
    return out


def analysis_sample(df: pd.DataFrame) -> pd.DataFrame:
    """The core short-term-rental sample used for prices, occupancy and the model:
    active, short-term (min stay < 28 nights), price inside the outlier bounds."""
    return df[(df.is_active == 1) & (df.is_midterm == 0) & (df.price_outlier == 0)].copy()
