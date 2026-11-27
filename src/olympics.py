"""Olympics-effect analysis. Heavy files (calendar, reviews) are queried with DuckDB straight
from the .csv.gz files, so nothing large is ever loaded into pandas.

Windows (nights):
* Games nights       : 6-21 February (the Games ran 6-22 Feb 2026; the 22nd is departure day)
* Reference nights   : 12 Jan-1 Feb and 9-29 Mar - three normal weeks before and after,
                       skipping Milan Fashion Week (24 Feb-2 Mar 2026). Same calendar dates are
                       used for 2025, the no-Games control year.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from . import config as C

TREND_SNAPSHOTS = sorted(p.name for p in C.RAW.iterdir() if (p / "listings.csv.gz").exists()) if C.RAW.exists() else []


def connect(memory_limit: str = "1GB", threads: int = 2) -> duckdb.DuckDBPyConnection:
    """DuckDB with a hard memory cap, safe on a 4 GB laptop."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'; SET threads={threads}; SET preserve_insertion_order=false")
    return con


def calendar_sql(snapshot: str) -> str:
    """Read only the columns we need; works for old (with price) and new (without price) layouts."""
    return (f"read_csv('{C.RAW / snapshot / 'calendar.csv.gz'}', header=true, quote='\"', "
            f"null_padding=true, all_varchar=true)")


def listings_sql(snapshot: str) -> str:
    return f"read_csv_auto('{C.RAW / snapshot / 'listings.csv.gz'}', header=true, quote='\"')"


def window_case(year: int) -> str:
    return f"""CASE
        WHEN d BETWEEN DATE '{year}-02-06' AND DATE '{year}-02-21' THEN 'Games nights'
        WHEN d BETWEEN DATE '{year}-01-12' AND DATE '{year}-02-01'
          OR d BETWEEN DATE '{year}-03-09' AND DATE '{year}-03-29' THEN 'Reference nights' END"""


def _active_calendar(snapshot: str) -> str:
    """Calendar rows of listings that are active in that snapshot (>=1 review in last 12 months),
    so dormant listings with permanently closed calendars do not dilute the signal."""
    return f"""
    act AS (SELECT CAST(id AS BIGINT) id, neighbourhood_cleansed AS nb FROM {listings_sql(snapshot)}
            WHERE TRY_CAST(number_of_reviews_ltm AS INT) > 0),
    cal AS (SELECT CAST(c.listing_id AS BIGINT) listing_id, CAST(c.date AS DATE) d,
                   (c.available IN ('f', 'false')) AS unavailable,
                   TRY_CAST(c.minimum_nights AS INT) AS min_nights, act.nb
            FROM {calendar_sql(snapshot)} c JOIN act ON act.id = CAST(c.listing_id AS BIGINT))"""


def nightly_unavailability(con, snapshot: str, start: str, end: str) -> pd.DataFrame:
    """Share of active listings unavailable (booked OR blocked) for each night in [start, end]."""
    q = f"""WITH {_active_calendar(snapshot)}
    SELECT d AS night, count(*) AS listings, avg(unavailable::INT) AS unavailable_share,
           avg(min_nights) AS avg_min_nights
    FROM cal WHERE d BETWEEN DATE '{start}' AND DATE '{end}' GROUP BY d ORDER BY d"""
    df = con.sql(q).df()
    df["snapshot"] = snapshot
    return df


def window_summary(con, snapshot: str, year: int, by_neighbourhood: bool = False) -> pd.DataFrame:
    """Unavailable share and minimum nights in Games vs reference windows (optionally per neighbourhood)."""
    grp = "nb, " if by_neighbourhood else ""
    q = f"""WITH {_active_calendar(snapshot)},
    w AS (SELECT *, {window_case(year)} AS win FROM cal)
    SELECT {grp} win AS "window", count(DISTINCT listing_id) AS listings,
           avg(unavailable::INT) AS unavailable_share, avg(min_nights) AS avg_min_nights,
           median(min_nights) AS median_min_nights
    FROM w WHERE win IS NOT NULL GROUP BY {grp} win ORDER BY {grp} win"""
    df = con.sql(q).df()
    df["snapshot"], df["year"] = snapshot, year
    return df


def flat_price_check(con, snapshot: str = "2025-03-13") -> pd.DataFrame:
    """How many listings have more than one distinct calendar price over the next 365 days?"""
    q = f"""WITH c AS (SELECT listing_id, TRY_CAST(replace(replace(price, '$', ''), ',', '') AS DOUBLE) p
                       FROM {calendar_sql(snapshot)})
    SELECT count(*) AS listings, sum((n_prices > 1)::INT) AS listings_with_varying_price,
           avg((n_prices > 1)::INT) AS share_varying
    FROM (SELECT listing_id, count(DISTINCT p) AS n_prices FROM c WHERE p IS NOT NULL GROUP BY 1)"""
    return con.sql(q).df()


# --- Supply over time ---------------------------------------------------------
def listing_panel(snapshots: list[str]) -> pd.DataFrame:
    """One row per (snapshot, listing) with a few light columns. ~25k rows x 23 snapshots."""
    cols = ["id", "host_id", "neighbourhood_cleansed", "room_type", "number_of_reviews_ltm",
            "number_of_reviews", "first_review", "minimum_nights", "price"]
    frames = []
    for s in snapshots:
        df = pd.read_csv(C.RAW / s / "listings.csv.gz", usecols=lambda c: c in cols, low_memory=False)
        df["snapshot"] = pd.Timestamp(s)
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    panel["neighbourhood"] = panel.pop("neighbourhood_cleansed").str.title()
    panel["active"] = panel["number_of_reviews_ltm"].fillna(0) > 0
    first_seen = panel.groupby("id")["snapshot"].min().rename("first_seen")
    return panel.join(first_seen, on="id")


# --- Reviews (realised stays) -------------------------------------------------
def weekly_reviews(con, reviews_snapshot: str = "2026-03-27", start: str = "2024-12-01") -> pd.DataFrame:
    """Reviews per ISO week. Guests review within 14 days of check-out, so reviews lag stays by ~1 week."""
    q = f"""SELECT date_trunc('week', CAST(date AS DATE)) AS week, count(*) AS reviews
    FROM read_csv('{C.RAW / reviews_snapshot / 'reviews.csv.gz'}', header=true, quote='\"', all_varchar=true)
    WHERE CAST(date AS DATE) >= DATE '{start}' AND CAST(date AS DATE) < DATE '{reviews_snapshot}'
    GROUP BY 1 ORDER BY 1"""
    return con.sql(q).df()


def reviews_by_neighbourhood(con, windows: dict[str, tuple[str, str]], reviews_snapshot: str = "2026-03-27") -> pd.DataFrame:
    """Review counts per neighbourhood in named date windows."""
    cases = " ".join(f"WHEN d BETWEEN DATE '{a}' AND DATE '{b}' THEN '{k}'" for k, (a, b) in windows.items())
    q = f"""WITH r AS (SELECT CAST(listing_id AS BIGINT) lid, CAST(date AS DATE) d
                       FROM read_csv('{C.RAW / reviews_snapshot / 'reviews.csv.gz'}', header=true, quote='\"', all_varchar=true)),
    l AS (SELECT CAST(id AS BIGINT) id, neighbourhood_cleansed nb FROM {listings_sql(reviews_snapshot)})
    SELECT l.nb AS neighbourhood, CASE {cases} END AS win, count(*) AS reviews
    FROM r JOIN l ON l.id = r.lid WHERE win IS NOT NULL GROUP BY 1, 2"""
    df = con.sql(q).df().pivot(index="neighbourhood", columns="win", values="reviews").fillna(0)
    df.index = df.index.str.title()
    return df
