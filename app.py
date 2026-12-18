"""
app.py  -  FairWheels frontend.  Run with:  streamlit run app.py

This file only displays results. All data work lives in core/.
"""
import io
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from core.service import prepare
from core import views

ROOT = Path(__file__).parent
# the default dataset is the cleaned file produced by our own pipeline
DEFAULT_FILE = ROOT / "cleaned_cars.csv"

BACKGROUND, CARD, CRIMSON = "#0D0D0D", "#181818", "#E63946"
TEXT, MUTED, GREY, AMBER = "#F2F2F2", "#A0A0A0", "#8D99AE", "#F4A261"

st.set_page_config(page_title="FairWheels", layout="wide")

st.markdown(f"""
<style>
.stApp {{ background: {BACKGROUND}; color: {TEXT}; }}
h1, h2, h3, p, label, li {{ font-family: Georgia, 'Times New Roman', serif; }}
h1 {{ font-size: 2.4rem !important; letter-spacing: -0.5px; }}
[data-testid="stSidebar"] {{ background: {CARD}; }}
[data-testid="stMetric"] {{ background: {CARD}; padding: 14px 16px;
                            border-radius: 8px; border: 1px solid #2A2A2A; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.85rem; }}
.block-container {{ padding-top: 3rem; max-width: 1200px; }}
.kicker {{ color: {CRIMSON}; letter-spacing: 3px; font-size: 0.8rem;
           text-transform: uppercase; margin-bottom: 0; }}
.stApp .hero {{ font-family: Georgia, serif; font-size: 3.4rem !important;
                line-height: 1.1 !important; margin: 0.3rem 0 1rem 0; }}
.hero em {{ color: {CRIMSON}; font-style: italic; }}
.scale {{ position: relative; height: 14px; border-radius: 7px; margin: 34px 0 6px 0;
          display: flex; overflow: visible; }}
.scale div {{ height: 100%; }}
.pin {{ position: absolute; top: -9px; width: 4px; height: 32px; background: {TEXT};
        border-radius: 2px; transform: translateX(-2px); }}
.pin span {{ position: absolute; top: -22px; left: 50%; transform: translateX(-50%);
             font-size: 0.8rem; white-space: nowrap; color: {TEXT}; }}
.ticks {{ display: flex; justify-content: space-between; color: {MUTED};
          font-size: 0.78rem; margin-bottom: 14px; }}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": "#3A3A3A",
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#262626", "grid.linewidth": 0.6,
    "legend.facecolor": BACKGROUND, "legend.edgecolor": "#3A3A3A",
})


@st.cache_resource(show_spinner="Preparing the data and training the model...")
def load_default():
    """Run the pipeline once on the bundled dataset; Streamlit remembers it."""
    if not DEFAULT_FILE.exists():
        raise FileNotFoundError(
            "cleaned_cars.csv is missing from this deployment. "
            "Upload a CSV in the sidebar, or add cleaned_cars.csv to the project.")
    return prepare(DEFAULT_FILE)


@st.cache_resource(show_spinner="Cleaning your file and training the model...",
                   max_entries=2)
def load_upload(content, name):
    """Same, for an uploaded file."""
    file = io.BytesIO(content)
    file.name = name
    return prepare(file)


def new_chart(title, x_label, y_label):
    """An empty chart that already has a title and axis labels."""
    figure, axes = plt.subplots(figsize=(7, 4.2))
    axes.set_title(title, loc="left", fontsize=12)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    return figure, axes


def show(figure, place=st):
    figure.tight_layout()
    place.pyplot(figure)
    plt.close(figure)


# ---------------- data source (the default dataset loads on its own) ----------------
st.sidebar.title("FairWheels")
source = st.sidebar.radio("Data source", ["Cleaned 2023 dataset", "Upload CSV"])
upload = None
if source == "Upload CSV":
    upload = st.sidebar.file_uploader("CSV file", type=["csv"])
    if upload is None:
        st.info("Choose a CSV file in the sidebar, or switch back to the bundled dataset.")
        st.stop()

try:
    if upload is None:
        result = load_default()
    else:
        result = load_upload(upload.getvalue(), upload.name)
except Exception as error:
    st.error(f"Could not process this data: {error}")
    st.stop()

data = result["cleaned_data"]
scores = result["model_evaluation"]
predictor = result["model"]
source_key = upload.name if upload is not None else "bundled"
st.sidebar.caption(f"{len(data):,} cleaned listings loaded")

# ---------------- explore controls ----------------
options = views.filter_options(data)
st.sidebar.header("Market filters")
make = st.sidebar.selectbox("Make", ["All makes"] + options["makes"])
years = st.sidebar.slider("Model year", options["year_low"], options["year_high"],
                          (options["year_low"], options["year_high"]))
max_mileage = st.sidebar.slider("Max mileage (km)", 0, options["mileage_high"],
                                options["mileage_high"])
log_scale = st.sidebar.checkbox("Log-scale price")
remove_outliers = st.sidebar.checkbox("Exclude price outliers", value=True)
shown = views.filter_data(data, make, years, max_mileage, remove_outliers)

overview, checker, explore, model_tab = st.tabs(
    ["Overview", "Price check", "Market explorer", "Model performance"])

# ================= Overview =================
with overview:
    st.markdown('<p class="kicker">Pakistan used-car fair-deal checker</p>'
                '<p class="hero">Know what a used car is <em>really</em> worth.</p>',
                unsafe_allow_html=True)
    st.write("FairWheels estimates what a used car should cost in Pakistan from "
             "PakWheels listings, then compares that estimate with the seller's "
             "price and explains the result.")
    stats = views.overview_stats(data)
    columns = st.columns(4)
    columns[0].metric("Listings analysed", f"{result['raw_rows']:,}")
    columns[1].metric("Median price", views.million(stats["median"]))
    columns[2].metric("Makes / models", f"{stats['makes']} / {stats['models']}")
    columns[3].metric("Fair-price band", f"±{views.THRESHOLD}%")

    st.subheader("How it works")
    one, two, three = st.columns(3)
    one.markdown("**1. Describe the car**  \nMake, model, year, mileage, engine, "
                 "city, transmission and the asking price.")
    two.markdown("**2. Get the fair price**  \nA Random Forest trained on "
                 "log(price) predicts what similar cars sell for.")
    three.markdown("**3. Read the verdict**  \nUnderpriced, fair or overpriced, "
                   "with reasons drawn from similar listings.")
    st.caption(views.DISCLAIMER)

# ================= Price check =================
with checker:
    st.header("Price check")
    left, right = st.columns(2)
    car_make = left.selectbox("Car make", views.checker_options(data)["makes"])
    lists = views.checker_options(data, car_make)
    car_model = right.selectbox("Car model", lists["models"])
    usual = views.typical_car(data, car_make, car_model)

    with st.form("car_form"):
        left, right = st.columns(2)
        year = left.number_input("Year", 1950, 2023,
                                 min(max(usual["year"], 1950), 2023))
        engine = right.number_input("Engine (cc)", 600, 8000,
                                    min(max(usual["engine"], 600), 8000))
        mileage = left.number_input("Mileage (km)", 0, 5_000_000,
                                    min(max(usual["mileage"], 0), 5_000_000))
        city = right.selectbox("City", lists["cities"],
                               index=lists["cities"].index(usual["city"]))
        transmission = left.radio(
            "Transmission", lists["transmissions"], horizontal=True,
            index=lists["transmissions"].index(usual["transmission"]))
        asking = right.number_input("Seller's asking price (PKR)", min_value=0,
                                    value=0, step=50_000)
        pressed = st.form_submit_button("Check this price", type="primary")

    if pressed and asking <= 0:
        st.warning("Please enter the asking price.")
    elif pressed:
        car = {"make": car_make, "model": car_model, "year": int(year),
               "engine": int(engine), "mileage": int(mileage),
               "city": city, "transmission": transmission}
        # kept in session_state so the result stays after a download click
        st.session_state["last"] = {
            "source": source_key, "car": car, "asking": asking,
            "answer": views.check_deal(data, predictor, car, asking)}

    last = st.session_state.get("last")
    if last and last["source"] == source_key:
        answer, car, asking = last["answer"], last["car"], last["asking"]
        low, high = views.price_band(answer["fair_price"])

        message = (f"**{answer['verdict']}**: the asking price is "
                   f"{answer['difference']:+.1f}% against the predicted fair price.")
        if answer["verdict"] == "Overpriced":
            st.error(message)
        elif answer["verdict"] == "Underpriced":
            st.warning(message)
        else:
            st.success(message)

        under_end, over_start = views.scale_cuts()
        pin = views.scale_position(answer["difference"])
        st.markdown(f"""
<div class="scale">
  <div style="width:{under_end}%; background:#2A9D8F; border-radius:7px 0 0 7px"></div>
  <div style="width:{over_start - under_end}%; background:{GREY}"></div>
  <div style="width:{100 - over_start}%; background:{CRIMSON}; border-radius:0 7px 7px 0"></div>
  <div class="pin" style="left:{pin}%"><span>{answer['difference']:+.1f}%</span></div>
</div>
<div class="ticks"><span>Underpriced</span><span>Fair (±{views.THRESHOLD}%)</span>
<span>Overpriced</span></div>""", unsafe_allow_html=True)

        columns = st.columns(4)
        columns[0].metric("Fair price", views.million(answer["fair_price"]))
        columns[1].metric("Fair range", f"{low / 1e6:.1f}–{high / 1e6:.1f}M")
        columns[2].metric("Asking price", views.million(asking))
        columns[3].metric("Difference", f"{answer['difference']:+.1f}%")

        text_col, chart_col = st.columns([1, 1])
        with text_col:
            st.subheader("Why")
            for reason in answer["reasons"]:
                st.markdown(f"- {reason}")
            st.caption(f"On test cars the model's average error is about "
                       f"{views.error_percent(scores, data):.0f}% of the median "
                       f"price. {views.DISCLAIMER}")
            st.download_button("Download this price check",
                               views.verdict_report(car, asking, answer),
                               "fairwheels_price_check.txt", "text/plain")
        with chart_col:
            if answer["similar_prices"]:
                figure, axes = new_chart("Where your price sits",
                                         "Price (PKR million)", "Similar listings")
                axes.hist(answer["similar_prices"], bins=25, color=GREY,
                          label="Similar listings")
                axes.axvspan(low / 1e6, high / 1e6, color=CRIMSON, alpha=0.15,
                             label=f"Fair range (±{views.THRESHOLD}%)")
                axes.axvline(answer["fair_price"] / 1e6, color=CRIMSON,
                             linewidth=2, label="Predicted fair price")
                axes.axvline(asking / 1e6, color=AMBER, linestyle="--",
                             linewidth=2, label="Asking price")
                axes.legend(fontsize=8)
                show(figure)

        st.subheader("Similar listings")
        if not answer["similar"]:
            st.write("No similar listings found.")
        else:
            for column, ad in zip(st.columns(3), answer["similar"]):
                with column.container(border=True):
                    st.markdown(f"**{ad['make']} {ad['model']}, {ad['year']}**")
                    st.subheader(views.million(ad["price"]))
                    st.write(f"{ad['mileage']:,} km · {ad['transmission']} · {ad['city']}")

    with st.expander("How the verdict is calculated"):
        st.write(f"The model predicts a fair price from the car's details. If the "
                 f"asking price is within ±{views.THRESHOLD}% of it, the deal is "
                 f"Fair. More than {views.THRESHOLD}% above is Overpriced, more "
                 f"than {views.THRESHOLD}% below is Underpriced. Reasons come from "
                 "listings of the same make and model with a nearby year.")

# ================= Market explorer =================
with explore:
    st.header("Market explorer")
    st.write(f"{len(shown):,} listings match the filters in the sidebar.")

    if shown.empty:
        st.info("No listings match. Widen the filters in the sidebar.")
    else:
        left, right = st.columns(2)
        scale = "log" if log_scale else "linear"

        prices = [p / 1_000_000 for p in views.price_values(shown)]
        figure, axes = new_chart("Price distribution", "Price (PKR million)", "Listings")
        bins = 40
        if log_scale:
            low_p, high_p = min(prices), max(prices)
            high_p = max(high_p, low_p * 1.01)
            bins = [low_p * (high_p / low_p) ** (i / 40) for i in range(41)]
            bins[-1] = max(prices + [bins[-1]])
        axes.hist(prices, bins=bins, color=CRIMSON, label="Listings")
        axes.set_xscale(scale)
        axes.legend()
        show(figure, left)

        names, averages = views.average_price_by_make(shown)
        figure, axes = new_chart("Average price by make",
                                 "Average price (PKR million)", "Make")
        axes.barh(names, averages, color=CRIMSON, label="Average price")
        axes.set_xscale(scale)
        axes.legend(loc="lower right")
        show(figure, right)

        figure, axes = new_chart("Price vs mileage", "Mileage (1,000 km)",
                                 "Price (PKR million)")
        colours = [CRIMSON, GREY, AMBER]
        for number, (name, (km, price)) in enumerate(views.scatter_points(shown).items()):
            axes.scatter(km, price, s=8, alpha=0.5, label=name,
                         color=colours[number % len(colours)])
        axes.set_yscale(scale)
        axes.legend(title="Transmission")
        show(figure, left)

        model_years, means, medians = views.price_by_year(shown)
        figure, axes = new_chart("Average price by year", "Model year",
                                 "Price (PKR million)")
        axes.plot(model_years, means, color=CRIMSON, marker="o", label="Mean")
        axes.plot(model_years, medians, color=GREY, linestyle="--", label="Median")
        axes.set_yscale(scale)
        axes.legend()
        show(figure, right)

        fuels, groups = views.price_by_fuel(shown)
        figure, axes = new_chart("Price by fuel type", "Fuel type",
                                 "Price (PKR million)")
        boxes = axes.boxplot(groups, patch_artist=True,
                             boxprops={"facecolor": CRIMSON},
                             medianprops={"color": TEXT},
                             whiskerprops={"color": MUTED},
                             capprops={"color": MUTED},
                             flierprops={"markeredgecolor": MUTED, "markersize": 3})
        axes.set_xticks(range(1, len(fuels) + 1), fuels)
        axes.set_yscale(scale)
        axes.legend([boxes["boxes"][0], boxes["medians"][0]],
                    ["Middle 50% of prices", "Median"])
        show(figure, left)

    with st.expander("Descriptive statistics and correlation"):
        st.dataframe(result["statistics"])
        st.dataframe(result["correlation"])

    st.subheader("Export")
    left, right = st.columns(2)
    left.download_button("Download cleaned CSV", views.csv_bytes(data),
                         "fairwheels_cleaned.csv", "text/csv")
    right.download_button("Download summary report",
                          views.summary_report(result, shown),
                          "fairwheels_report.txt", "text/plain")

# ================= Model performance =================
with model_tab:
    st.header("Model performance")
    st.caption("Random Forest trained on log(price) · 80/20 train/test split")
    columns = st.columns(3)
    columns[0].metric("MAE (PKR)", f"{scores['MAE']:,.0f}")
    columns[1].metric("R² on test set", f"{scores['R2']:.3f}")
    columns[2].metric("Median baseline MAE (PKR)", f"{scores['Baseline MAE']:,.0f}")
    st.write(f"Trained on {scores['Training rows']:,} listings, tested on "
             f"{scores['Testing rows']:,}.")

    left, right = st.columns(2)
    figure, axes = new_chart("Test error (lower is better)", "Method", "MAE (PKR)")
    axes.bar(["Median baseline"], [scores["Baseline MAE"]], color=GREY,
             label="Median baseline")
    axes.bar(["Random Forest"], [scores["MAE"]], color=CRIMSON, label="Random Forest")
    axes.legend()
    show(figure, left)

    names, importance = views.importance_table(predictor)
    figure, axes = new_chart("What the model relies on", "Importance (%)", "Car detail")
    axes.barh(names, importance, color=CRIMSON, label="Importance")
    axes.legend(loc="lower right")
    show(figure, right)

    st.subheader("Where the model is weak")
    st.write("Rare makes have few examples to learn from, and for very expensive "
             "cars the same percentage error means a large rupee error. The "
             "model is also trained without the top 1% of prices.")
    st.write(f"Overall, the average error is about "
             f"{views.error_percent(scores, data):.0f}% of the median price.")

st.divider()
st.caption(f"{views.DISCLAIMER} Data: Pakistan Used Car Prices 2023 by "
           "talhabarkaatahmad (Kaggle, scraped from PakWheels) · CC BY-SA 4.0")
st.caption("Adan Muskan · Wafa Zahra · Sabra Batool — Fatima Jinnah Women University")
