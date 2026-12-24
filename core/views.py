"""
views.py  -  prepares ready-to-show data for app.py  (Adan's part).

app.py is only allowed to draw. Every filter, average and comparison
that the screen needs is done here.
"""
import math

import pandas as pd

THRESHOLD = 15                      # the fair-price band, in percent
DISCLAIMER = ("Prices come from 2023 listings and may differ "
              "from today's market.")


def sorted_words(series):
    """Unique values of a column, as an A-Z list of text."""
    return sorted(series.astype(str).unique())


def filter_options(df):
    """The lowest and highest values that the sliders and dropdowns need."""
    year_low, year_high = int(df["year"].min()), int(df["year"].max())
    mileage_high = int(df["mileage"].max())
    return {
        "makes": sorted_words(df["make"]),
        "year_low": year_low,
        "year_high": max(year_high, year_low + 1),   # a slider needs low < high
        "mileage_high": max(mileage_high, 1),
    }


def filter_data(df, make, years, max_mileage, remove_outliers):
    """Keep only the rows that match the controls."""
    keep = df["year"].between(years[0], years[1]) & (df["mileage"] <= max_mileage)
    if make != "All makes":
        keep = keep & (df["make"] == make)
    if remove_outliers:
        keep = keep & ~df["price_outlier"]           # ~ means "not"
    return df[keep]


# ---------- data for the 5 charts (plain lists, ready to plot) ----------

def price_values(df):
    """Prices in PKR, for the histogram."""
    return df["price"].tolist()


def average_price_by_make(df, top=10):
    """The most listed makes and their average price, cheapest first."""
    common = df["make"].value_counts().head(top).index
    averages = df[df["make"].isin(common)].groupby("make")["price"].mean()
    averages = averages.sort_values()
    return averages.index.tolist(), (averages / 1_000_000).tolist()


def scatter_points(df, limit=3000):
    """Mileage and price, one group per transmission (the legend)."""
    sample = df.sample(min(len(df), limit), random_state=42)
    groups = {}
    for name, rows in sample.groupby("transmission"):
        groups[str(name)] = ((rows["mileage"] / 1000).tolist(),
                             (rows["price"] / 1_000_000).tolist())
    return groups


def price_by_year(df):
    """Model year with its average and median price."""
    table = df.groupby("year")["price"].agg(["mean", "median"])
    return (table.index.tolist(),
            (table["mean"] / 1_000_000).tolist(),
            (table["median"] / 1_000_000).tolist())


def price_by_fuel(df, top=5):
    """One list of prices for each common fuel type, for the box plot."""
    names = df["fuel"].value_counts().head(top).index.tolist()
    groups = [(df.loc[df["fuel"] == name, "price"] / 1_000_000).tolist()
              for name in names]
    return [str(name) for name in names], groups


# ---------- Fair-Deal Checker ----------

def by_popularity(series):
    """Unique values, the most common one first."""
    return series.astype(str).value_counts().index.tolist()


def checker_options(df, make=None):
    """Dropdown lists (most common first). With a make: only its models."""
    rows = df if make is None else df[df["make"] == make]
    return {
        "makes": by_popularity(df["make"]),
        "models": by_popularity(rows["model"]),
        "cities": by_popularity(df["city"]),
        "transmissions": sorted_words(df["transmission"]),
    }


def typical_car(df, make, model):
    """Sensible starting values for the form (median and most common value)."""
    rows = df[(df["make"] == make) & (df["model"] == model)]
    return {
        "year": int(rows["year"].median()),
        "engine": int(rows["engine"].median()),
        "mileage": int(rows["mileage"].median()),
        "city": by_popularity(rows["city"])[0],
        "transmission": by_popularity(rows["transmission"])[0],
    }


def find_similar(df, make, model, year):
    """Same make and model, nearby year. Widen the years only if needed."""
    same = df[(df["make"] == make) & (df["model"] == model)
              & df["use_for_training"]]
    for gap in (1, 3):                          # first +-1 year, then +-3
        similar = same[(same["year"] - year).abs() <= gap]
        if len(similar) >= 5:
            break
    return similar


def verdict_for(asking, fair):
    """Apply the +-15% rule. Returns (verdict, difference in percent)."""
    difference = round((asking - fair) / fair * 100, 6)  # rounding avoids 15.0000001
    if difference > THRESHOLD:
        return "Overpriced", difference
    if difference < -THRESHOLD:
        return "Underpriced", difference
    return "Fair", difference


SCALE_LIMIT = 40                    # the verdict scale runs from -40% to +40%


def scale_position(difference):
    """Where the marker sits on the verdict scale, as 0-100 (clamped)."""
    clamped = max(-SCALE_LIMIT, min(SCALE_LIMIT, difference))
    return (clamped + SCALE_LIMIT) / (2 * SCALE_LIMIT) * 100


def scale_cuts():
    """Where the -15% and +15% marks sit on the scale, as 0-100."""
    return scale_position(-THRESHOLD), scale_position(THRESHOLD)


def price_band(fair):
    """Lowest and highest asking price that still counts as Fair."""
    return fair * (1 - THRESHOLD / 100), fair * (1 + THRESHOLD / 100)


def overview_stats(df):
    """A few headline numbers for the Overview tab."""
    return {"median": float(df["price"].median()),
            "makes": int(df["make"].nunique()),
            "models": int(df["model"].nunique()),
            "cities": int(df["city"].nunique())}


def importance_table(predictor):
    """Feature names and their importance in percent, smallest first."""
    ordered = sorted(predictor.importances().items(), key=lambda pair: pair[1])
    return [name.capitalize() for name, _ in ordered], [v * 100 for _, v in ordered]


def verdict_report(car, asking, answer):
    """Text file for one price check."""
    low, high = price_band(answer["fair_price"])
    lines = ["FAIRWHEELS PRICE CHECK", "",
             f"Car: {car['make']} {car['model']} {car['year']}",
             f"Engine: {car['engine']} cc | Mileage: {car['mileage']:,} km",
             f"City: {car['city']} | Transmission: {car['transmission']}", "",
             f"Asking price: PKR {asking:,.0f}",
             f"Predicted fair price: PKR {answer['fair_price']:,.0f}",
             f"Fair range (+-{THRESHOLD}%): PKR {low:,.0f} to PKR {high:,.0f}",
             f"Difference: {answer['difference']:+.1f}%",
             f"Verdict: {answer['verdict']}", "", "Reasons"]
    lines += ["- " + reason for reason in answer["reasons"]]
    return "\n".join(lines + ["", DISCLAIMER])


def million(value):
    """3180000 -> 'PKR 3.18M'"""
    return f"PKR {value / 1_000_000:.2f}M"


def build_reasons(similar, car, asking):
    """Two or three short sentences taken from similar listings."""
    if len(similar) < 5:
        return [f"Only {len(similar)} similar listings were found, "
                "so treat this result with caution.",
                "The fair price comes from the model's general pattern."]

    low, high = similar["price"].quantile([0.25, 0.75])   # the middle half
    reasons = [f"The middle half of {len(similar):,} similar listings "
               f"sells between {million(low)} and {million(high)}."]

    typical = similar["mileage"].median()
    if car["mileage"] > typical * 1.15:
        word = "higher than"
    elif car["mileage"] < typical * 0.85:
        word = "lower than"
    else:
        word = "close to"
    reasons.append(f"Mileage of {car['mileage']:,} km is {word} the typical "
                   f"{typical:,.0f} km for these cars.")

    if asking > high:
        place = "above"
    elif asking < low:
        place = "below"
    else:
        place = "inside"
    reasons.append(f"The asking price is {place} that range.")
    return reasons


def closest_listings(same, car, scaler=None, count=3):
    """The listings of this make and model that look most like the car.

    With a Scaler, year, mileage and engine are put on the same scale, so a
    1-year gap and a 10,000 km gap can be added fairly. A different
    transmission adds a penalty of one step.
    """
    if len(same) == 0:
        return same
    if scaler is None:                                   # simple fallback
        ranked = same.assign(year_gap=(same["year"] - car["year"]).abs(),
                             km_gap=(same["mileage"] - car["mileage"]).abs())
        return ranked.sort_values(["year_gap", "km_gap"]).head(count)

    distance = pd.Series(0.0, index=same.index)
    for column in scaler.columns:
        spread = scaler.spread[column]
        if not spread or math.isnan(spread):             # no spread: ignore column
            spread = 1.0
        distance += ((same[column] - car[column]) / spread) ** 2
    distance += (same["transmission"] != car["transmission"]).astype(float)
    return same.assign(distance=distance).sort_values("distance").head(count)


def check_deal(df, predictor, car, asking, scaler=None):
    """Everything the checker screen needs, in one dictionary."""
    fair = predictor.predict(car)
    likely_low, likely_high = predictor.predict_range(car)
    verdict, difference = verdict_for(asking, fair)
    similar = find_similar(df, car["make"], car["model"], car["year"])
    same = df[(df["make"] == car["make"]) & (df["model"] == car["model"])
              & df["use_for_training"]]
    closest = closest_listings(same, car, scaler)

    return {
        "fair_price": fair,
        "likely_low": likely_low,
        "likely_high": likely_high,
        "verdict": verdict,
        "difference": difference,
        "reasons": build_reasons(similar, car, asking),
        "similar_prices": (similar["price"] / 1_000_000).tolist(),
        "similar": closest[["make", "model", "year", "price", "mileage",
                            "transmission", "city"]].to_dict("records"),
    }


# ---------- downloads ----------

def csv_bytes(df):
    """The cleaned table as CSV, for the download button."""
    return df.to_csv(index=False).encode("utf-8")


def summary_report(result, shown):
    """A short text report of the data, the model and the current view."""
    scores = result["model_evaluation"]
    lines = [
        "FAIRWHEELS SUMMARY REPORT",
        "",
        "Cleaning",
        result["cleaning_report"],
        "",
        "Model (Random Forest on log price, 80/20 split)",
        f"MAE: PKR {scores['MAE']:,.0f}",
        f"R2: {scores['R2']:.3f}",
        f"Median baseline MAE: PKR {scores['Baseline MAE']:,.0f}",
        "",
        "Current view",
        f"Listings shown: {len(shown):,}",
    ]
    if len(shown) > 0:
        lines.append(f"Median price: PKR {shown['price'].median():,.0f}")
    lines += [
        "",
        "Descriptive statistics (all cleaned rows)",
        result["statistics"].round(1).to_string(),
        "",
        "Correlation",
        result["correlation"].round(2).to_string(),
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


def error_percent(scores, df):
    """The model's average error as a share of the median price."""
    return scores["MAE"] / df["price"].median() * 100


# ---------- Overview, Budget Finder and extra charts ----------

def demo_car(df, predictor):
    """A typical car of the most listed model, with the model's fair price."""
    make, model = df.groupby(["make", "model"]).size().idxmax()
    car = {"make": make, "model": model}
    car.update(typical_car(df, make, model))
    return car, predictor.predict(car)


def price_drivers(predictor):
    """How much each car detail matters, as shares in percent (largest first)."""
    shares = predictor.importances()
    groups = [("Year", "Model year of the car", ["year"]),
              ("Mileage", "Kilometres driven", ["mileage"]),
              ("Engine", "Engine size in cc", ["engine"]),
              ("Make & Model", "Brand and variant", ["make", "model"]),
              ("City", "Where the car is listed", ["city"]),
              ("Transmission", "Automatic or manual", ["transmission"])]
    rows = [{"label": label, "detail": detail,
             "share": sum(shares.get(key, 0.0) for key in keys) * 100}
            for label, detail, keys in groups]
    return sorted(rows, key=lambda row: row["share"], reverse=True)


def depreciation(df, make, model, min_count=3):
    """Median price per model year for one car model (years with enough cars)."""
    rows = df[(df["make"] == make) & (df["model"] == model)
              & df["use_for_training"]]
    table = rows.groupby("year")["price"].agg(["median", "size"])
    table = table[table["size"] >= min_count]
    return table.index.tolist(), (table["median"] / 1_000_000).tolist()


def price_by_city(df, top=10, min_count=50):
    """Median price in the busiest cities, cheapest first."""
    counts = df["city"].value_counts()
    cities = counts[counts >= min_count].head(top).index
    if len(cities) == 0:                                 # small uploaded files
        cities = counts.head(top).index
    medians = df[df["city"].isin(cities)].groupby("city")["price"].median()
    medians = medians.sort_values()
    return medians.index.astype(str).tolist(), (medians / 1_000_000).tolist()


def budget_matches(df, budget, make="All makes", top=12, min_listings=5):
    """Car models whose typical price is within the fair band of a budget.

    Returns (rows for a table, number of matching models).
    """
    low, high = price_band(budget)
    rows = df[df["use_for_training"]]
    if make != "All makes":
        rows = rows[rows["make"] == make]
    table = rows.groupby(["make", "model"]).agg(
        listings=("price", "size"), year=("year", "median"),
        mileage=("mileage", "median"), price=("price", "median"))
    table = table[(table["listings"] >= min_listings)
                  & table["price"].between(low, high)]
    table = table.sort_values("listings", ascending=False)
    records = [{"Car": f"{make_} {model_}",
                "Listings": int(row["listings"]),
                "Typical year": int(row["year"]),
                "Typical mileage (km)": f"{int(row['mileage']):,}",
                "Median price (PKR)": f"{int(row['price']):,}"}
               for (make_, model_), row in table.head(top).iterrows()]
    return records, len(table)


def signed_percent(value, digits=0):
    """22.3 -> '+22%'. Uses a real minus sign for negatives."""
    return f"{value:+.{digits}f}%".replace("-", "\u2212")
