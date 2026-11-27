"""Market overview helpers: neighbourhood statistics and map drawing."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Polygon

from . import config as C
from . import viz

MIN_LISTINGS = 30  # neighbourhoods with fewer active short-term listings are not ranked


def neighbourhood_stats(sample: pd.DataFrame, all_listings: pd.DataFrame) -> pd.DataFrame:
    """Median price / occupancy / revenue per neighbourhood (analysis sample) plus supply counts."""
    g = sample.groupby("neighbourhood").agg(
        active_listings=("id", "size"),
        median_price_eur=("price_eur", "median"),
        median_occupancy_pct=("occ_rate", lambda s: 100 * s.median()),
        median_revenue_eur=("revenue_eur", "median"),
        median_dist_duomo_km=("dist_duomo_km", "median"),
        median_review_score=("review_score", "median"),
        share_entire_home_pct=("room_type", lambda s: 100 * (s == "Entire home/apt").mean()),
    )
    g["all_listings"] = all_listings.groupby("neighbourhood").size()
    g["ranked"] = g["active_listings"] >= MIN_LISTINGS
    return g.round(1).reset_index().sort_values("median_revenue_eur", ascending=False)


def load_geojson():
    with open(C.PROCESSED / "neighbourhoods.geojson") as f:
        gj = json.load(f)
    for feat in gj["features"]:  # match the title-case names used in the cleaned data
        feat["properties"]["neighbourhood"] = feat["properties"]["neighbourhood"].title()
    return gj


def _polygons(geometry):
    coords = geometry["coordinates"]
    rings = [p[0] for p in coords] if geometry["type"] == "MultiPolygon" else [coords[0]]
    return [np.array(r) for r in rings]


def choropleth(ax, values: pd.Series, bins: list[float], label_fmt: str, legend_title: str):
    """Draw neighbourhoods coloured by `values` (index = neighbourhood) in binned blue steps.
    Neighbourhoods without a value (too few listings) are drawn light gray."""
    gj = load_geojson()
    cmap = ListedColormap(viz.BLUE_RAMP[1: len(bins)])
    norm = BoundaryNorm(bins, cmap.N)
    patches, colors = [], []
    for feat in gj["features"]:
        v = values.get(feat["properties"]["neighbourhood"], np.nan)
        for ring in _polygons(feat["geometry"]):
            patches.append(Polygon(ring, closed=True))
            colors.append("#efefef" if pd.isna(v) else cmap(norm(v)))
    ax.add_collection(PatchCollection(patches, facecolor=colors, edgecolor="white", linewidth=0.6))
    ax.autoscale_view()
    ax.set_aspect(1 / np.cos(np.radians(C.DUOMO_LAT)))
    ax.axis("off")
    ax.plot(C.DUOMO_LON, C.DUOMO_LAT, marker="*", color=viz.ORANGE, ms=13, mec="white", mew=1)
    ax.annotate("Duomo", (C.DUOMO_LON, C.DUOMO_LAT), xytext=(6, 6), textcoords="offset points",
                fontsize=9, color=viz.TEXT, weight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(cmap.N)]
    labels = [label_fmt.format(bins[i], bins[i + 1]) for i in range(cmap.N)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#efefef"))
    labels.append(f"< {MIN_LISTINGS} listings")
    ax.legend(handles, labels, title=legend_title, loc="lower left", fontsize=8, title_fontsize=9)
