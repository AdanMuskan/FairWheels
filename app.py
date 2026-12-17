"""
app.py  -  FairWheels frontend (Adan).  Run with:  streamlit run app.py

This file only shows things. All data work is done inside core/.
"""
import io                                   # lets bytes behave like a file
import tempfile                             # a throw-away folder
from pathlib import Path                    # safe file paths

import matplotlib.pyplot as plt
import streamlit as st

from core.pipeline import run_pipeline
from core import views

# the default dataset sits in the data/ folder next to this file
DEFAULT_FILE = Path(__file__).parent / "data" / "pakwheels_used_car_data_v02.csv"

BACKGROUND, CARD, CRIMSON = "#0D0D0D", "#181818", "#E63946"
TEXT, MUTED, GREY = "#F2F2F2", "#A0A0A0", "#8D99AE"

# must be the first Streamlit command
st.set_page_config(page_title="FairWheels", page_icon="🚗", layout="wide")

# CSS written as a Python string: fonts and card style like the mockup
st.markdown(f"""
<style>
.stApp {{ background: {BACKGROUND}; color: {TEXT}; }}
h1, h2, h3, p, label, li {{ font-family: Georgia, 'Times New Roman', serif; }}
[data-testid="stSidebar"], [data-testid="stMetric"] {{ background: {CARD}; }}
[data-testid="stMetric"] {{ padding: 16px; border-radius: 12px;
                            border-top: 3px solid {CRIMSON}; }}
</style>
""", unsafe_allow_html=True)

# one look for every Matplotlib chart
plt.rcParams.update({
    "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif",
    "legend.facecolor": BACKGROUND, "legend.edgecolor": MUTED,
})


@st.cache_resource(show_spinner="Cleaning data and training the model...")
def load_default():
    """Run the whole pipeline once; Streamlit remembers the result."""
    with tempfile.TemporaryDirectory() as folder:
        return run_pipeline(DEFAULT_FILE, Path(folder) / "cleaned.csv")


@st.cache_resource(show_spinner="Cleaning your file and training the model...",
                   max_entries=2)
def load_upload(content, name):
    """Same, for an uploaded file."""
    file = io.BytesIO(content)
    file.name = name                        # the loader checks the file name
    with tempfile.TemporaryDirectory() as folder:
        return run_pipeline(file, Path(folder) / "cleaned.csv")


def new_chart(title, x_label, y_label):
    """An empty chart that already has a title and axis labels."""
    figure, axes = plt.subplots(figsize=(7, 4.2))
    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    return figure, axes


def show(figure, place=st):
    """Draw the chart, then close it so memory is freed."""
    figure.tight_layout()
    place.pyplot(figure)
    plt.close(figure)


# ================= F2: choose the data =================
st.sidebar.title("FairWheels")
source = st.sidebar.radio("Data", ["Default dataset", "Upload CSV"])
upload = None
if source == "Upload CSV":
    upload = st.sidebar.file_uploader("Choose a .csv file", type=["csv"])
    if upload is None:
        st.info("Upload a CSV file in the sidebar, or switch to the default dataset.")
        st.stop()                           # do not run the rest yet

try:
    if upload is None:
        result = load_default()
    else:
        result = load_upload(upload.getvalue(), upload.name)
except Exception as error:                  # show a message, not a crash
    st.error(f"Could not process this data: {error}")
    st.stop()

data = result["cleaned_data"]
scores = result["model_evaluation"]
predictor = result["model"]
st.sidebar.success(f"{len(data):,} cleaned listings loaded")

# ================= F4: controls for the charts =================
options = views.filter_options(data)
st.sidebar.header("Explore controls")
make = st.sidebar.selectbox("Make", ["All makes"] + options["makes"])
years = st.sidebar.slider("Model year", options["year_low"], options["year_high"],
                          (options["year_low"], options["year_high"]))
max_mileage = st.sidebar.slider("Max mileage (km)", 0, options["mileage_high"],
                                options["mileage_high"])
log_scale = st.sidebar.checkbox("Log-scale price")
remove_outliers = st.sidebar.checkbox("Remove price outliers", value=True)
shown = views.filter_data(data, make, years, max_mileage, remove_outliers)

home, checker, explore, model_tab = st.tabs(
    ["Home", "Fair-Deal Checker", "Explore", "Model results"])

# ================= Home =================
with home:
    st.caption("PAKISTAN USED-CAR FAIR-DEAL CHECKER")
    st.title("Know what a used car is really worth.")
    st.write("Enter a car's details and the asking price. FairWheels predicts a "
             "fair market price and tells you if the deal is overpriced, fair "
             "or underpriced, and why.")
    first, second, third = st.columns(3)
    first.metric("Listings analysed", f"{result['raw_rows']:,}")
    second.metric("Fair-price band", f"±{views.THRESHOLD}%")
    third.metric("Market snapshot", "2023")

# ================= Fair-Deal Checker =================
with checker:
    st.header("Is this price fair?")
    left, right = st.columns(2)
    # make and model are outside the form so the model list updates at once
    car_make = left.selectbox("Car make", views.checker_options(data)["makes"])
    lists = views.checker_options(data, car_make)
    car_model = right.selectbox("Car model", lists["models"])
    usual = views.typical_car(data, car_make, car_model)

    with st.form("car_form"):               # nothing runs until the button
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
        answer = views.check_deal(data, predictor, car, asking)

        message = (f"**{answer['verdict']}** — the asking price is "
                   f"{answer['difference']:+.1f}% compared with the fair price.")
        if answer["verdict"] == "Overpriced":
            st.error(message)
        elif answer["verdict"] == "Underpriced":
            st.warning(message)
        else:
            st.success(message)

        first, second, third = st.columns(3)
        first.metric("Fair price", views.million(answer["fair_price"]))
        second.metric("Asking price", views.million(asking))
        third.metric("Difference", f"{answer['difference']:+.1f}%")

        st.subheader("Why")
        for reason in answer["reasons"]:
            st.markdown(f"- {reason}")
        st.caption(f"The model's typical (median) test error is "
                   f"{scores['Typical error %']:.1f}%. {views.DISCLAIMER}")

        st.subheader("Similar listings")
        if not answer["similar"]:
            st.write("No similar listings found.")
        else:
            for column, ad in zip(st.columns(3), answer["similar"]):
                with column.container(border=True):
                    st.write(f"**{ad['make']} {ad['model']} · {ad['year']}**")
                    st.subheader(views.million(ad["price"]))
                    st.write(f"Mileage: {ad['mileage']:,} km")
                    st.write(f"{ad['transmission']} · {ad['city']}")

# ================= Explore: F3 (5 charts) and F6 (downloads) =================
with explore:
    st.header("The used-car market, mapped.")
    st.write(f"{len(shown):,} listings match your controls (see the sidebar).")

    if shown.empty:
        st.info("No listings match. Widen the controls in the sidebar.")
    else:
        left, right = st.columns(2)
        scale = "log" if log_scale else "linear"

        # 1. histogram
        prices = [p / 1_000_000 for p in views.price_values(shown)]
        figure, axes = new_chart("Price distribution", "Price (PKR million)", "Listings")
        bins = 40
        if log_scale:                       # equal-looking bars on a log axis
            low, high = min(prices), max(prices)
            high = max(high, low * 1.01)
            bins = [low * (high / low) ** (i / 40) for i in range(41)]
            bins[-1] = max(prices + [bins[-1]])
        axes.hist(prices, bins=bins, color=CRIMSON, label="Listings")
        axes.set_xscale(scale)
        axes.legend()
        show(figure, left)

        # 2. bar chart
        names, averages = views.average_price_by_make(shown)
        figure, axes = new_chart("Average price by make",
                                 "Average price (PKR million)", "Make")
        axes.barh(names, averages, color=CRIMSON, label="Average price")
        axes.set_xscale(scale)
        axes.legend(loc="lower right")
        show(figure, right)

        # 3. scatter plot
        figure, axes = new_chart("Price vs mileage", "Mileage (1,000 km)",
                                 "Price (PKR million)")
        colours = [CRIMSON, GREY, "#F4A261"]
        for number, (name, (km, price)) in enumerate(views.scatter_points(shown).items()):
            axes.scatter(km, price, s=8, alpha=0.5, label=name,
                         color=colours[number % len(colours)])
        axes.set_yscale(scale)
        axes.legend(title="Transmission")
        show(figure, left)

        # 4. line chart
        model_years, means, medians = views.price_by_year(shown)
        figure, axes = new_chart("Average price by year", "Model year",
                                 "Price (PKR million)")
        axes.plot(model_years, means, color=CRIMSON, marker="o", label="Mean")
        axes.plot(model_years, medians, color=GREY, linestyle="--", label="Median")
        axes.set_yscale(scale)
        axes.legend()
        show(figure, right)

        # 5. box plot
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

    st.subheader("Take it with you")
    left, right = st.columns(2)
    left.download_button("Download cleaned CSV", views.csv_bytes(data),
                         "fairwheels_cleaned.csv", "text/csv")
    right.download_button("Download summary report",
                          views.summary_report(result, shown),
                          "fairwheels_report.txt", "text/plain")

# ================= Model results: F5 =================
with model_tab:
    st.header("Model results")
    st.caption("Random Forest trained on log(price) · 80/20 train/test split")
    first, second, third = st.columns(3)
    first.metric("MAE (PKR)", f"{scores['MAE']:,.0f}")
    second.metric("R² on test set", f"{scores['R2']:.3f}")
    third.metric("Median baseline MAE (PKR)", f"{scores['Baseline MAE']:,.0f}")
    st.write(f"Trained on {scores['Training rows']:,} listings, tested on "
             f"{scores['Testing rows']:,}.")

    figure, axes = new_chart("Test error (lower is better)", "Method", "MAE (PKR)")
    axes.bar(["Median baseline"], [scores["Baseline MAE"]], color=GREY,
             label="Median baseline")
    axes.bar(["Random Forest"], [scores["MAE"]], color=CRIMSON, label="Random Forest")
    axes.legend()
    show(figure)

    st.subheader("Where the model is weak")
    if scores["Rare make MAE"] is not None:
        st.write(f"Rare makes (under 100 training cars): MAE PKR "
                 f"{scores['Rare make MAE']:,.0f}")
    st.write(f"Most expensive 10% of test cars: MAE PKR "
             f"{scores['Expensive car MAE']:,.0f}")

st.divider()
st.caption(f"{views.DISCLAIMER} Data: Pakistan Used Car Prices 2023 by "
           "talhabarkaatahmad (Kaggle, scraped from PakWheels) · CC BY-SA 4.0")
st.caption("Adan Muskan · Wafa Zahra · Sabra Batool — Fatima Jinnah Women University")
