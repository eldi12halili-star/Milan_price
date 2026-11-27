"""Shared paths and analysis constants. Every assumption used in the project lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

MAIN_SNAPSHOT = "2026-09-19"

# --- Olympics -------------------------------------------------------------
GAMES_START = "2026-02-06"
GAMES_END = "2026-02-22"          # closing ceremony; nights 6-21 Feb are "Games nights"
BASELINE_SNAPSHOT = "2025-01-24"  # same lead time, one year earlier (February 2025, no Games)
PRE_GAMES_SNAPSHOT = "2026-01-22" # last snapshot before opening day

# --- Cleaning rules -------------------------------------------------------
PRICE_MIN_EUR = 20      # below this: placeholder or data error
PRICE_MAX_EUR = 1500    # above this (~top 0.5%): luxury outliers or typos (e.g. EUR 88,100)
MIDTERM_MIN_NIGHTS = 28 # listings with min stay >= 28 nights are mid-term rentals, not short-term

# --- Occupancy model (Inside Airbnb "San Francisco" method) ----------------
REVIEW_RATE = 0.50      # share of stays that leave a review
AVG_STAY_NIGHTS = 3     # average stay length; we use max(3, minimum_nights)
MAX_OCCUPANCY = 0.70    # cap: no listing assumed booked more than 70% of the year
MAX_NIGHTS = round(365 * MAX_OCCUPANCY)  # 255 nights

# --- Geography ------------------------------------------------------------
DUOMO_LAT, DUOMO_LON = 45.4642, 9.1900
