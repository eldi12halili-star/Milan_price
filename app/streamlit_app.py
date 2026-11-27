"""Milan Short-Term Rental Dashboard.

Run from the repository root:
    streamlit run app/streamlit_app.py

The app only reads small precomputed files from data/processed/ (built by the notebooks),
so it starts in seconds and uses little memory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import modeling as md  # noqa: E402

DATA = ROOT / "data" / "processed"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
GAMES_BG = "rgba(244,114,48,0.15)"
BLUE_SCALE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
LAYOUT = dict(template="plotly_white", font=dict(size=13), margin=dict(l=10, r=10, t=50, b=10),
              hoverlabel=dict(bgcolor="white"), colorway=[BLUE, ORANGE, "#00b894"])
CREDIT = ("Data: [Inside Airbnb](https://insideairbnb.com/get-the-data/) · Milan · snapshot 19 Sep 2026 "
          "(Olympics: monthly snapshots Nov 2024 – Sep 2026) · licensed CC BY 4.0")

st.set_page_config(page_title="Milan Short-Term Rentals", page_icon="🏠", layout="wide")


# --- Data loaders (cached) ------------------------------------------------------
@st.cache_data
def load_listings():
    return pd.read_parquet(DATA / "listings_clean.parquet")


@st.cache_data
def load_parquet(name: str):
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data
def load_geojson():
    """Neighbourhood shapes. Plotly's geo renderer (d3) wants exterior rings clockwise, the opposite of
    the GeoJSON standard; with the wrong order a polygon is read as 'the whole globe minus the shape'."""
    gj = json.loads((DATA / "neighbourhoods.geojson").read_text())

    def signed_area(ring):
        return sum(x1 * y2 - x2 * y1 for (x1, y1, *_), (x2, y2, *_) in zip(ring, ring[1:])) / 2

    for f in gj["features"]:
        f["properties"]["neighbourhood"] = f["properties"]["neighbourhood"].title()
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            for i, ring in enumerate(poly):
                ccw = signed_area(ring) > 0
                if (i == 0 and ccw) or (i > 0 and not ccw):  # exterior clockwise, holes counter-clockwise
                    ring.reverse()
    return gj


@st.cache_resource
def load_model():
    return joblib.load(DATA / "price_model.joblib")


def sample(df: pd.DataFrame) -> pd.DataFrame:
    """Active short-term listings with a plausible price (same rule as the notebooks)."""
    return df[(df.is_active == 1) & (df.is_midterm == 0) & (df.price_outlier == 0)]


def footer():
    st.divider()
    st.caption(CREDIT + ". Prices are **asking prices**, not paid prices. Occupancy and revenue are **estimates** "
               "from reviews (50% review rate, 3-night stays or the minimum stay if longer, 70% cap).")


def neighbourhood_map(g: pd.DataFrame, title: str) -> go.Figure:
    """Choropleth drawn as filled polygons on a plain lon/lat chart. Fully self-contained: no map tiles,
    no WebGL and no files from a CDN, so it also works offline and on old laptops."""
    vals = g.set_index("neighbourhood")
    vmin, vmax = vals.value.min(), vals.value.max()
    colorscale = px.colors.make_colorscale(BLUE_SCALE)
    fig = go.Figure()
    for f in load_geojson()["features"]:
        name = f["properties"]["neighbourhood"]
        g_ = f["geometry"]
        polys = g_["coordinates"] if g_["type"] == "MultiPolygon" else [g_["coordinates"]]
        if name in vals.index:
            r = vals.loc[name]
            color = px.colors.sample_colorscale(colorscale, [(r.value - vmin) / (vmax - vmin or 1)])[0]
            hover = (f"<b>{name}</b><br>{r.listings:.0f} listings<br>Median price €{r.price:.0f}/night<br>"
                     f"Est. occupancy {r.occ:.0%}<br>Est. revenue €{r.revenue:,.0f}/yr")
        else:
            color, hover = "#efefef", f"<b>{name}</b><br>too few listings"
        for poly in polys:
            ring = poly[0]
            fig.add_scatter(x=[p[0] for p in ring], y=[p[1] for p in ring], fill="toself", fillcolor=color,
                            mode="lines", line=dict(color="white", width=0.8), hoverinfo="text", text=hover,
                            hoveron="fills", showlegend=False)
    fig.add_scatter(x=[9.19], y=[45.4642], mode="markers+text", text=["Duomo"], textposition="top right",
                    marker=dict(symbol="star", size=14, color=ORANGE, line=dict(color="white", width=1)),
                    hoverinfo="skip", showlegend=False)
    # invisible trace that only carries the colour bar
    fig.add_scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(colorscale=colorscale, cmin=vmin, cmax=vmax, color=[vmin],
                                colorbar=dict(title="", thickness=12)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1 / np.cos(np.radians(45.46)))
    fig.update_layout(**LAYOUT, height=560, title=title + " by neighbourhood (gray = too few listings)",
                      plot_bgcolor="white")
    return fig


# --- Page 1: Market map ------------------------------------------------------------
def page_market():
    st.title("Milan short-term rental market")
    st.caption("Where listings are, what they charge and how full they are. Snapshot: 19 September 2026.")
    df = load_listings()

    with st.sidebar:
        st.subheader("Filters")
        rooms = st.multiselect("Room type", sorted(df.room_type.unique()), default=["Entire home/apt", "Private room"])
        min_n = st.slider("Hide neighbourhoods with fewer listings than", 10, 100, 30, step=10)
    a = sample(df[df.room_type.isin(rooms)])
    act = df[(df.is_active == 1) & df.room_type.isin(rooms)]
    if a.empty:
        st.warning("No listings for this filter.")
        return

    c = st.columns(5)
    c[0].metric("Active listings", f"{len(act):,}", help="Has a price and at least 1 review in the last 12 months")
    c[1].metric("Median price", f"€{a.price_eur.median():.0f}/night")
    c[2].metric("Median est. occupancy", f"{a.occ_rate.median():.0%}")
    c[3].metric("Median est. revenue", f"€{a.revenue_eur.median():,.0f}/yr")
    c[4].metric("Active listings with CIN", f"{(act.license_status == 'CIN').mean():.0%}")

    metrics = {"Median nightly price (EUR)": ("price_eur", "median"),
               "Median estimated occupancy (%)": ("occ_rate", "median"),
               "Median estimated annual revenue (EUR)": ("revenue_eur", "median"),
               "Active short-term listings": ("id", "size")}
    choice = st.radio("Colour the map by", list(metrics), horizontal=True)
    col, how = metrics[choice]
    g = a.groupby("neighbourhood").agg(value=(col, how), listings=("id", "size"),
                                       price=("price_eur", "median"), occ=("occ_rate", "median"),
                                       revenue=("revenue_eur", "median")).reset_index()
    if col == "occ_rate":
        g["value"] *= 100
    g = g[g.listings >= min_n]

    left, right = st.columns([3, 2])
    with left:
        fig = neighbourhood_map(g, choice)
        st.plotly_chart(fig, width="stretch")
    with right:
        top = g.nlargest(15, "value").sort_values("value")
        fmt = "{:.0f}%" if col == "occ_rate" else ("{:,.0f}" if col == "id" else "€{:,.0f}")
        fig = go.Figure(go.Bar(x=top.value, y=top.neighbourhood, orientation="h", marker_color=BLUE,
                               text=[fmt.format(v) for v in top.value], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{text}<extra></extra>"))
        fig.update_layout(**LAYOUT, height=560, title="Top 15 neighbourhoods", xaxis_title=choice,
                          xaxis_range=[0, top.value.max() * 1.25])
        st.plotly_chart(fig, width="stretch")

    st.subheader("Who are the hosts?")
    l2, r2 = st.columns(2)
    order = ["Single listing", "2-4 listings", "5-10 listings", "11+ listings"]
    ht = act.host_type.value_counts(normalize=True).reindex(order).mul(100)
    fig = go.Figure(go.Bar(x=order, y=ht.values, marker_color=[BLUE, "#6aabf1", "#9dc8f7", ORANGE],
                           text=[f"{v:.0f}%" for v in ht.values], textposition="outside"))
    fig.update_layout(**LAYOUT, height=340, title="Share of active listings by host size",
                      yaxis_title="Share of active listings (%)", xaxis_title="Listings managed by the host")
    l2.plotly_chart(fig, width="stretch")
    perf = a.groupby("host_type").agg(**{"Median price (EUR)": ("price_eur", "median"),
                                         "Median occupancy (%)": ("occ_rate", lambda s: round(100 * s.median(), 1)),
                                         "Median revenue (EUR)": ("revenue_eur", "median"),
                                         "Median review score": ("review_score", "median")}).reindex(order)
    r2.markdown("**Performance by host size** (active short-term listings)")
    r2.dataframe(perf.round(2), width="stretch")
    r2.caption("Professional managers (11+ listings) charge the most but fill fewer nights and get lower scores.")
    footer()


# --- Page 2: Olympics --------------------------------------------------------------
def games_band(fig):
    fig.add_vrect(x0="2026-02-06", x1="2026-02-22", fillcolor=GAMES_BG, line_width=0,
                  annotation_text="Winter Olympics", annotation_position="top left")


def page_olympics():
    st.title("What did the Milano Cortina 2026 Olympics change?")
    st.caption("Games: 6–22 February 2026. Every comparison uses the same dates one year earlier (no Games) as control.")

    c = st.columns(4)
    c[0].metric("Olympic nights taken 2 weeks before", "58%", "+13 pts vs normal pattern",
                help="Unavailable (booked or blocked) share of Games nights in the 22 Jan 2026 calendar vs normal nights, minus the same gap in 2025")
    c[1].metric("Guest reviews in Games weeks", "+75% YoY", "≈ +19% above trend")
    c[2].metric("Listings, 4 months before Games", "+6.5%", "no drop after")
    c[3].metric("New listings still listed after 5 months", "79%", "+4 pts vs 2025 cohort")

    st.info("**No Olympic prices in the public data.** Inside Airbnb calendar prices are empty (Jun–Nov 2025), removed "
            "(from Dec 2025) or a flat base price (Jan–May 2025), and listing prices are missing for Dec 2025–Mar 2026. "
            "So this page measures **demand, supply and stays**, not prices.")

    n26, n25 = load_parquet("olympics_nightly_2026"), load_parquet("olympics_nightly_2025")
    n25 = n25.assign(night=pd.to_datetime(n25.night) + pd.DateOffset(years=1))
    fig = go.Figure()
    fig.add_scatter(x=n26.night, y=n26.unavailable_share * 100, name="2026 nights (calendar of 22 Jan 2026)",
                    line=dict(color=BLUE, width=2.5), hovertemplate="%{x|%a %d %b}: %{y:.0f}%<extra>2026</extra>")
    fig.add_scatter(x=n25.night, y=n25.unavailable_share * 100, name="Same dates 2025, no Games (calendar of 24 Jan 2025)",
                    line=dict(color=GRAY, width=2), hovertemplate="%{x|%d %b}: %{y:.0f}%<extra>2025</extra>")
    games_band(fig)
    fig.update_layout(**LAYOUT, height=420, title="Share of active listings unavailable per night",
                      yaxis=dict(title="Unavailable: booked or blocked (%)", range=[0, 100]), xaxis_title="Night",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

    l, r = st.columns(2)
    wr = load_parquet("olympics_weekly_reviews")
    wr["week"] = pd.to_datetime(wr.week)
    w26 = wr[wr.week >= "2025-12-29"]
    w25 = wr[(wr.week >= "2024-12-30") & (wr.week < "2025-03-17")].assign(week=lambda d: d.week + pd.Timedelta(days=364))
    fig = go.Figure()
    fig.add_scatter(x=w26.week, y=w26.reviews, name="2026", mode="lines+markers", line=dict(color=BLUE))
    fig.add_scatter(x=w25.week, y=w25.reviews, name="Same weeks 2025", mode="lines+markers", line=dict(color=GRAY))
    games_band(fig)
    fig.update_layout(**LAYOUT, height=380, title="Guest reviews per week (proxy for real stays)",
                      yaxis_title="Reviews per week", xaxis_title="Week starting", legend=dict(orientation="h", y=-0.25))
    l.plotly_chart(fig, width="stretch")

    tr = load_parquet("olympics_supply_trend").reset_index()
    tr = tr.iloc[:-1]  # last month cannot be gap-filled
    fig = go.Figure()
    fig.add_scatter(x=tr.snapshot, y=tr.on_platform_gapfilled, name="On the platform (gap-filled)",
                    mode="lines+markers", line=dict(color=BLUE))
    fig.add_scatter(x=tr.snapshot, y=tr.listings_seen, name="Raw snapshot count", line=dict(color=GRAY, dash="dot"))
    games_band(fig)
    fig.update_layout(**LAYOUT, height=380, title="Listings in Milan, Nov 2024 – Aug 2026",
                      yaxis=dict(title="Listings", range=[15000, 27500]), legend=dict(orientation="h", y=-0.25))
    r.plotly_chart(fig, width="stretch")

    st.subheader("Which neighbourhoods felt it most?")
    nb = load_parquet("olympics_neighbourhood_effect").reset_index().sort_values("games_effect_pp")
    venues = {"Scalo Romana", "Porta Romana", "Lodi - Corvetto", "San Siro", "Rogoredo"}
    fig = go.Figure(go.Bar(
        x=nb.games_effect_pp, y=nb.neighbourhood, orientation="h",
        marker_color=[ORANGE if n in venues else BLUE for n in nb.neighbourhood],
        text=[f"+{v:.0f}" for v in nb.games_effect_pp], textposition="outside", cliponaxis=False,
        customdata=nb[["active_listings", "games_nights_unavailable_%"]],
        hovertemplate="<b>%{y}</b><br>Games effect: +%{x:.1f} pts<br>%{customdata[0]} active listings<br>"
                      "Games nights unavailable: %{customdata[1]:.0f}%<extra></extra>"))
    fig.add_vline(x=13.4, line_dash="dash", line_color=GRAY, annotation_text="city +13")
    fig.update_layout(**LAYOUT, height=900, xaxis_title="Extra unavailable nights vs 2025 (percentage points)",
                      title="Games effect by neighbourhood (orange = Olympic Village / venue area)")
    st.plotly_chart(fig, width="stretch")

    l, r = st.columns(2)
    surv = load_parquet("olympics_cohort_survival").T
    surv.index = surv.index.str.capitalize()
    surv.columns = ["Games 2026", "Control 2025"]
    l.markdown("**Did Games entrants stay?** New listings first seen in Dec–Jan (2026 vs one year earlier)")
    l.dataframe(surv.apply(lambda c: [f"{v:,.0f}" if i == 0 else f"{v:.0%}" for i, v in enumerate(c)]),
                width="stretch")
    hosts = load_parquet("olympics_new_hosts").T
    hosts.index = hosts.index.str.capitalize()
    hosts.columns = ["Games 2026", "Control 2025"]
    r.markdown("**First-time hosts** (new account and only new listings)")
    r.dataframe(hosts.apply(lambda c: [f"{v:,.0f}" if i == 0 else f"{v:.0%}" for i, v in enumerate(c)]),
                width="stretch")
    st.caption("Games entrants stayed as often as a normal cohort. First-time hosts were 24% more numerous, mostly "
               "single-listing owners, and churned slightly more (71% vs 77% still active 5–8 months later).")
    footer()


# --- Page 3: Price estimator -------------------------------------------------------
AMENITY_LABELS = {k: md.LABELS[k] for k in md.AMENITY_FEATURES}


def page_estimator():
    st.title("Fair price estimator")
    st.caption("Describe your listing. The model compares it with ~15,000 active Milan listings and returns a fair "
               "nightly price and a range (15th–85th percentile of similar listings).")
    bundle = load_model()
    comps = load_parquet("comparables")
    nbs = load_parquet("neighbourhood_stats")
    d = bundle["defaults"]

    with st.form("listing"):
        c1, c2, c3 = st.columns(3)
        with c1:
            nb = st.selectbox("Neighbourhood", bundle["categories"]["neighbourhood"],
                              index=bundle["categories"]["neighbourhood"].index("Isola"))
            room = st.selectbox("Room type", bundle["categories"]["room_type"],
                                index=bundle["categories"]["room_type"].index("Entire home/apt"))
            guests = st.slider("Guests", 1, 12, 4)
        with c2:
            bedrooms = st.slider("Bedrooms", 0, 6, 1)
            beds = st.slider("Beds", 1, 10, 2)
            baths = st.select_slider("Bathrooms", [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], value=1.0)
        with c3:
            score = st.slider("Review score (stars)", 3.0, 5.0, 4.8, step=0.05)
            n_rev = st.number_input("Number of reviews", 0, 2000, 40)
            min_n = st.slider("Minimum nights", 1, 27, 2)
            superhost = st.checkbox("Superhost")
        st.markdown("**Amenities**")
        cols = st.columns(5)
        chosen = {}
        for i, (k, label) in enumerate(AMENITY_LABELS.items()):
            default = k in {"has_air_conditioning", "has_washer", "has_tv", "has_coffee_maker"}
            chosen[k] = cols[i % 5].checkbox(label, value=default)
        submitted = st.form_submit_button("Estimate fair price", type="primary")

    base_amen = d["n_amenities"] - sum(d[k] for k in md.AMENITY_FEATURES)  # amenities not in our list
    row = {**d, **{k: int(v) for k, v in chosen.items()}, "neighbourhood": nb, "room_type": room,
           "accommodates": guests, "bedrooms": bedrooms, "beds": beds, "bathrooms": baths,
           "review_score": score, "log_reviews": np.log2(1 + n_rev), "minimum_nights": min_n,
           "superhost": int(superhost), "n_amenities": base_amen + sum(chosen.values())}
    res = md.predict_range(bundle, pd.DataFrame([row])).iloc[0]

    occ = nbs.set_index("neighbourhood").median_occupancy_pct.get(nb, np.nan)
    c = st.columns(4)
    c[0].metric("Fair nightly price", f"€{res.fair:.0f}")
    c[1].metric("Fair range", f"€{res.low:.0f} – €{res.high:.0f}")
    if pd.notna(occ):
        c[2].metric(f"Median occupancy in {nb}", f"{occ:.0f}%")
        c[3].metric("Est. annual revenue at fair price", f"€{res.fair * 365 * occ / 100:,.0f}",
                    help="Fair price × median estimated occupancy of the neighbourhood")

    # What-if: add one missing amenity at a time
    gains = []
    for k, on in chosen.items():
        if not on and k not in ("has_gym", "has_pool"):  # building features, not a realistic upgrade
            alt = {**row, k: 1, "n_amenities": row["n_amenities"] + 1}
            gains.append((AMENITY_LABELS[k], md.predict_range(bundle, pd.DataFrame([alt])).iloc[0].fair - res.fair))
    extra_guest = md.predict_range(bundle, pd.DataFrame([{**row, "accommodates": guests + 1}])).iloc[0].fair - res.fair
    gains.append(("+1 guest capacity", extra_guest))
    gains = pd.DataFrame(gains, columns=["upgrade", "eur"]).sort_values("eur", ascending=False).head(8)

    l, r = st.columns([2, 3])
    with l:
        st.markdown("**What could raise your price?** Model estimate for each single upgrade")
        g = gains.sort_values("eur")
        fig = go.Figure(go.Bar(x=g.eur, y=g.upgrade, orientation="h",
                               marker_color=[BLUE if v >= 0 else GRAY for v in g.eur],
                               text=[f"{v:+.0f} €" for v in g.eur], textposition="outside", cliponaxis=False))
        lo, hi = min(0, g.eur.min()), max(1, g.eur.max())
        fig.update_layout(**LAYOUT, height=360, xaxis_title="Change in fair price (EUR per night)",
                          xaxis_range=[lo - 0.35 * (hi - lo) if lo < 0 else 0, hi * 1.25])
        st.plotly_chart(fig, width="stretch")
        st.caption("Associations in asking prices, not guaranteed effects.")
    with r:
        sim = comps[(comps.neighbourhood == nb) & (comps.room_type == room)]
        sim = sim.assign(dist=(sim.accommodates - guests).abs() + 2 * (sim.bedrooms.fillna(1) - bedrooms).abs()
                              + 2 * (sim.bathrooms.fillna(1) - baths).abs())
        sim = sim.nsmallest(12, ["dist"]).sort_values("price_eur")
        st.markdown(f"**Similar listings in {nb}** ({room}, closest by guests, bedrooms and bathrooms)")
        st.dataframe(
            sim[["accommodates", "bedrooms", "bathrooms", "review_score", "number_of_reviews", "price_eur", "occ_rate"]]
            .rename(columns={"accommodates": "guests", "review_score": "score", "number_of_reviews": "reviews",
                             "price_eur": "price (EUR)", "occ_rate": "est. occupancy"})
            .style.format({"price (EUR)": "€{:.0f}", "est. occupancy": "{:.0%}", "score": "{:.2f}", "bathrooms": "{:.1f}", "bedrooms": "{:.0f}"}),
            width="stretch", hide_index=True, height=360)

    m = bundle["metrics"]
    st.caption(f"Model: gradient boosting on log price, trained on {m['n_listings']:,} active short-term listings "
               f"(snapshot {m['snapshot']}). Test error: €{m['test_mae_model']:.0f}/night on average vs "
               f"€{m['test_mae_baseline']:.0f} for the neighbourhood × room type median. The range contains the real "
               f"asking price for {m['range_coverage']:.0%} of test listings. Luxury listings (€300+) are under-predicted.")
    footer()


pg = st.navigation([
    st.Page(page_market, title="Market Map", icon="🗺️", default=True),
    st.Page(page_olympics, title="Olympics Effect", icon="⛷️", url_path="olympics"),
    st.Page(page_estimator, title="Price Estimator", icon="💶", url_path="estimator"),
])
with st.sidebar:
    st.markdown("### Milan STR analysis")
    st.caption("For small hosts, B&Bs and property managers. Built with Inside Airbnb data (CC BY 4.0).")
pg.run()
