"""Download Inside Airbnb data for Milan into data/raw/<snapshot_date>/.

Inside Airbnb publishes a new Milan snapshot about once a month. This project uses:

* MAIN_SNAPSHOT      - latest snapshot, used for the market analysis and the pricing model.
* OLYMPICS_SNAPSHOTS - snapshots around the Milano Cortina 2026 Winter Olympics
                       (Games: 6-22 February 2026). Calendars from snapshots taken
                       BEFORE the Games still contain the Olympic dates as future days.
* TREND_SNAPSHOTS    - every monthly snapshot from November 2024 to the latest one. Only
                       listings.csv.gz is downloaded; it is used to count listings and
                       follow hosts over time.

Files are streamed to disk (never fully loaded into memory), and files that already
exist are skipped, so the script can be re-run after an interruption.

Usage:
    python scripts/download_data.py              # everything the notebooks need (~700 MB)
    python scripts/download_data.py --main-only  # only the latest snapshot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

BASE_URL = "https://data.insideairbnb.com/italy/lombardy/milan"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

MAIN_SNAPSHOT = "2026-09-19"

# Before the Games: autumn baseline, Christmas, and the last snapshot before opening day.
# After the Games: right after, one month after, and the start of summer.
OLYMPICS_SNAPSHOTS = {
    "2025-01-24": "baseline",  # one year earlier: calendar covers February 2025 (no Games)
    # One of the last calendars with a filled price column; it reaches past the Games. Used only
    # to document that the calendar price is the listing's flat base price, not a per-date price.
    "2025-03-13": "evidence",
    "2025-09-22": "pre",
    "2025-12-26": "pre",
    "2026-01-22": "pre",
    "2026-02-25": "post",
    "2026-03-27": "post",
    "2026-06-25": "post",
}

# All monthly Milan snapshots found on the data server (checked 2026-11-27).
TREND_SNAPSHOTS = [
    "2024-11-20", "2024-12-20", "2025-01-24", "2025-02-17", "2025-03-13",
    "2025-04-17", "2025-05-16",
    "2025-06-19", "2025-07-22", "2025-08-21", "2025-09-22", "2025-10-25",
    "2025-11-23", "2025-12-26", "2026-01-22", "2026-02-25", "2026-03-27",
    "2026-04-24", "2026-05-26", "2026-06-25", "2026-07-20", "2026-08-27",
    MAIN_SNAPSHOT,
]

MAIN_FILES = [
    "data/listings.csv.gz",
    "data/calendar.csv.gz",
    "data/reviews.csv.gz",
    "visualisations/neighbourhoods.geojson",
]


def download(snapshot: str, remote_path: str) -> Path:
    """Stream one file to data/raw/<snapshot>/<file name>. Skip it if it exists."""
    target = RAW_DIR / snapshot / Path(remote_path).name
    if target.exists() and target.stat().st_size > 0:
        print(f"  skip  {snapshot}/{target.name} (already downloaded)")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{snapshot}/{remote_path}"
    tmp = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                f.write(chunk)
    tmp.rename(target)
    print(f"  done  {snapshot}/{target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main-only", action="store_true", help="download only the latest snapshot")
    args = parser.parse_args()

    print(f"Main snapshot {MAIN_SNAPSHOT}")
    for f in MAIN_FILES:
        download(MAIN_SNAPSHOT, f)
    if args.main_only:
        return 0

    print("Olympics snapshots (listings + calendar)")
    for snap in OLYMPICS_SNAPSHOTS:
        download(snap, "data/listings.csv.gz")
        download(snap, "data/calendar.csv.gz")

    # Reviews from the first snapshot after the Games still include listings that
    # left the platform later, so Olympic-period reviews are less affected by survivorship.
    download("2026-03-27", "data/reviews.csv.gz")

    print("Monthly trend snapshots (listings only)")
    for snap in TREND_SNAPSHOTS:
        download(snap, "data/listings.csv.gz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
