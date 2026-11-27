# Milan Short-Term Rental Market Analysis (2026)

**What drives price and occupancy for short-term rentals in Milan, and what did the Milano Cortina 2026 Winter Olympics change?**

A data project for small hosts, B&B owners and small property managers. It uses public [Inside Airbnb](https://insideairbnb.com/get-the-data/) data: the 19 September 2026 snapshot (25,338 listings, 15,385 active short-term listings) and 23 monthly snapshots from November 2024 to September 2026.

📄 **[One-page business summary](reports/business_summary.md)**, 7 findings with a concrete action for each.
📊 **Dashboard:** market map, Olympics effect, fair price estimator (`streamlit run app/streamlit_app.py`).

![Dashboard](reports/figures/dashboard_market.png)

---

## Key findings

### 1. The centre wins on price, Centrale wins on revenue
Duomo listings ask a median **€283 a night**, against a city median of €164. But **Centrale**, around the main station, earns the highest median revenue (**≈ €20,500 a year**), because its listings are booked 31% of the year vs 18% in Duomo. Beyond 3 km from the Duomo, prices flatten at €130–145.

![Map](reports/figures/map_price_revenue.png)

### 2. Size, location and a few amenities set the price
Holding other features constant: **+22% per extra bathroom, +13% per bedroom, +5% per extra guest, −10% per km from the Duomo**. Among everyday amenities, a **dishwasher (+6%)**, **air conditioning (+4%)** and an **elevator (+4%)** matter most. Superhost status, self check-in and showing a CIN do not raise the *price*, but they go with fuller calendars.

![Price drivers](reports/figures/price_drivers_effects.png)

### 3. The Olympics filled Milan early
Two weeks before opening day, **58% of Olympic nights were already booked or blocked, vs 38% of normal nights**. That is **13 points** above the same dates in 2025. Guest reviews during the Games weeks rose **+75% year-on-year**, about 19% above the normal trend. The biggest lift came around the **Olympic Village (Scalo Romana, +20 points)**.

![Olympics calendar](reports/figures/olympics_calendar.png)

### 4. Supply grew before the Games, and new hosts stayed
Listings grew **+6.5%** in the four months before the Games and **did not drop** after. **79%** of listings that joined in Dec 2025–Jan 2026 were still online five months later, against 75% for the same cohort a year earlier.

![Supply](reports/figures/olympics_supply.png)

### 5. A fair-price model that beats the simple benchmark
A gradient-boosting model predicts a listing's nightly price with a mean error of **€54**. The benchmark (median of the same neighbourhood × room type) misses by **€69**, so the model is **22% better**. The result holds in all 5 cross-validation folds. The dashboard turns the model into a price estimator with a fair range.

![Pricing model](reports/figures/pricing_model.png)

**Also:** 37% of listings belong to managers with 11+ listings. They charge 22% more than single hosts but fill fewer nights and get lower ratings. **93%** of active listings show a valid CIN (national ID code).

---

## How to run

Requires Python 3.10+. Everything runs on a laptop with 4 GB of RAM: large files are queried with DuckDB straight from the compressed `.csv.gz` (1 GB memory cap) and never loaded into pandas.

```bash
git clone <this-repo-url> && cd milan-str-analysis
```

```bash
pip install -r requirements.txt
```

```bash
python scripts/download_data.py
```

That downloads ~700 MB into `data/raw/` (not in Git). Use `--main-only` for just the latest snapshot (~200 MB, enough for notebooks 01–03 and 05).

Run the notebooks in order (`notebooks/01_…` to `05_…`). They write small Parquet files to `data/processed/`. These outputs are **already committed**, so you can start the dashboard without downloading anything:

```bash
streamlit run app/streamlit_app.py
```

## Repository structure

```
├── scripts/download_data.py   # reproducible download of all snapshots
├── src/                       # reusable code: cleaning, market, olympics (DuckDB), modeling, chart style
├── notebooks/                 # 01 cleaning · 02 market overview · 03 price drivers · 04 olympics · 05 pricing model
├── data/processed/            # small cleaned files + model (~3 MB) used by the dashboard
├── app/streamlit_app.py       # dashboard: Market Map · Olympics Effect · Price Estimator
└── reports/                   # business_summary.md, figures/, market_map.html (interactive Folium map)
```

## Data and method

| Snapshot(s) | Use |
|---|---|
| 2026-09-19 | Market analysis, price drivers, pricing model |
| 2025-01-24 | Control calendar (February 2025, no Games) |
| 2025-09-22, 2025-12-26, 2026-01-22 | Pre-Games calendars that include the Olympic nights |
| 2026-02-25, 2026-03-27, 2026-06-25 | Post-Games listings; reviews from 2026-03-27 |
| All 23 monthly snapshots, Nov 2024 – Sep 2026 | Supply trend, new listings, cohort survival |

* **Price:** text like `"$1,234.00"` converted to a number. The `$` is cosmetic: the raw quote in the file says `"currency": "EUR"`.
* **Active listing:** has a price and at least one review in the last 12 months. **Short-term:** minimum stay under 28 nights.
* **Outliers:** prices below €20 or above €1,500 (top ~0.5%; the maximum was €88,100) are removed.
* **Occupancy (Inside Airbnb method):** reviews in last 12 months ÷ 50% review rate × max(3 nights, minimum stay), capped at 255 nights (70% of the year). It matches Inside Airbnb's own published estimate exactly.
* **Revenue:** estimated booked nights × current asking price.
* **Olympics:** difference-in-differences. (Games nights − normal nights) in 2026, minus the same gap on the same dates in 2025, at the same lead time.
* **Supply:** Inside Airbnb misses some listings in some months (e.g. March 2026). A listing counts as on the platform if seen that month, or both before and after it.

## Limits

* **Asking prices, not paid prices.** Discounts, fees and the real booked price are not in the data.
* **Occupancy and revenue are estimates** based on reviews and the assumptions above.
* **An unavailable calendar night can be booked or blocked by the host.** The calendar cannot tell them apart.
* **No Olympic prices.** Public Inside Airbnb calendars have empty prices (Jun–Nov 2025), no price column (from Dec 2025), or a flat base price copied to every day (Jan–May 2025). Listing prices are missing for Dec 2025–Mar 2026. So the Olympics are measured through demand, stays and supply, not price.
* `instant_bookable` is empty in the 2026 data, so instant booking could not be tested.
* Price effects are **statistical associations**, not proven causes.

## Data credit

Data from **[Inside Airbnb](https://insideairbnb.com/)**, Milan, Lombardy, Italy, licensed under [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Inside Airbnb is an independent project, not affiliated with Airbnb.
