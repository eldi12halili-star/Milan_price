# Milan Short-Term Rental Market Analysis (2026)

In February 2026, Milan hosted the Winter Olympics. I wanted to answer two questions for small hosts in the city: what actually sets the price and occupancy of a short-term rental in Milan, and did the Games change anything?

The project uses public [Inside Airbnb](https://insideairbnb.com/get-the-data/) data. The main snapshot is from 19 September 2026 (25,338 listings, of which 15,385 are active short-term rentals). For the Olympics part I used 23 monthly snapshots, from November 2024 to September 2026.

If you only read one thing, read the [one-page business summary](reports/business_summary.md). It has seven findings, each with a concrete action for a host. There is also a Streamlit dashboard with a market map, the Olympics results and a price estimator.

![Dashboard](reports/figures/dashboard_market.png)

---

## Key findings

### 1. The centre wins on price, Centrale wins on revenue

This was the result I found most interesting. Duomo listings ask a median of €283 a night, against €164 for the whole city. But the highest median revenue is in Centrale, around the main station: about €20,500 a year. Centrale listings are booked 31% of the year, Duomo listings only 18%. More than 3 km from the Duomo, prices stop falling and stay around €130–145.

![Map](reports/figures/map_price_revenue.png)

### 2. Size, location and a few amenities set the price

With other features held constant, each extra bathroom goes with a 22% higher price, each bedroom with 13% and each extra guest with 5%. Every km away from the Duomo costs about 10%. The everyday amenities that matter most are a dishwasher (+6%), air conditioning (+4%) and an elevator (+4%).

Superhost status, self check-in and a visible CIN do not raise the price. They do go with much fuller calendars.

![Price drivers](reports/figures/price_drivers_effects.png)

### 3. The Olympics filled Milan early

Two weeks before opening day, 58% of Olympic nights were already booked or blocked. For normal nights the figure was 38%. Compared with the same dates in 2025, that is a gap 13 points wider. Guest reviews during the Games weeks rose 75% year-on-year, about 19% above the normal trend. The area around the Olympic Village (Scalo Romana) had the biggest lift, at +20 points.

![Olympics calendar](reports/figures/olympics_calendar.png)

### 4. Supply grew before the Games, and new hosts stayed

Listings grew 6.5% in the four months before the Games. They did not drop afterwards. Of the listings that joined in December 2025 and January 2026, 79% were still online five months later. The same cohort a year earlier kept 75%.

![Supply](reports/figures/olympics_supply.png)

### 5. A fair-price model that beats the simple benchmark

A gradient-boosting model predicts a listing's nightly price with a mean absolute error of €54. The obvious benchmark, the median price for the same neighbourhood and room type, misses by €69. So the model is 22% better, and this holds in all 5 cross-validation folds. In the dashboard, the model becomes a price estimator that gives a fair range for a listing.

![Pricing model](reports/figures/pricing_model.png)

Two smaller points: 37% of listings belong to managers with 11 or more listings. They charge 22% more than single hosts, but they fill fewer nights and get lower ratings. And 93% of active listings show a valid CIN (the national ID code for rentals).

---

## How to run

You need Python 3.10 or newer. Everything runs on a laptop with 4 GB of RAM. The large files are queried with DuckDB directly from the compressed `.csv.gz` files, with a 1 GB memory cap, so they never load into pandas.

```bash
git clone https://github.com/eldi12halili-star/Milan_price.git
cd Milan_price
pip install -r requirements.txt
python scripts/download_data.py
```

The download script puts about 700 MB into `data/raw/`, which is not in Git. With `--main-only` it gets only the latest snapshot (about 200 MB). That is enough for notebooks 01–03 and 05.

Run the notebooks in order, from `01_…` to `05_…`. They write small Parquet files to `data/processed/`. These outputs are already committed, so you can start the dashboard without downloading anything:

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

Some definitions and choices:

- Price comes as text like `"$1,234.00"` and is converted to a number. The `$` sign is only formatting. The raw data says `"currency": "EUR"`.
- A listing is *active* if it has a price and at least one review in the last 12 months. It is *short-term* if the minimum stay is under 28 nights.
- Prices below €20 or above €1,500 are removed as outliers. That is the top ~0.5%; the maximum was €88,100.
- Occupancy follows the Inside Airbnb method: reviews in the last 12 months, divided by a 50% review rate, multiplied by max(3 nights, minimum stay), capped at 255 nights (70% of the year). My numbers match Inside Airbnb's own published estimate.
- Revenue is estimated booked nights multiplied by the current asking price.
- The Olympics effect is a difference-in-differences: the gap between Games nights and normal nights in 2026, minus the same gap on the same dates in 2025, measured at the same lead time.
- Inside Airbnb misses some listings in some months (March 2026, for example). For the supply trend, a listing counts as present in a month if it was seen that month, or both before and after it.

## Limits

The prices are asking prices, not paid prices. Discounts, fees and the real booked price are not in the data. Occupancy and revenue are estimates that depend on the assumptions above. An unavailable calendar night can be a booking or a night the host blocked, and the data cannot tell them apart.

I could not measure Olympic prices. The public calendars have empty prices for June–November 2025, no price column from December 2025, and a flat base price copied to every day for January–May 2025. Listing prices are also missing for December 2025 to March 2026. So I measured the Games through demand, stays and supply instead of price.

`instant_bookable` is empty in the 2026 data, so I could not test instant booking. The price effects are statistical associations, not proven causes.

## Data credit

Data from [Inside Airbnb](https://insideairbnb.com/), Milan, Lombardy, Italy, licensed under [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Inside Airbnb is an independent project, not affiliated with Airbnb.
