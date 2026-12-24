"""
app.py  -  FairWheels frontend.  Run with:  streamlit run app.py

This file only displays results. All data work lives in core/.
"""
import io
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from core import views
from core.service import prepare

ROOT = Path(__file__).parent
DEFAULT_FILE = ROOT / "cleaned_cars.csv"          # the cleaned dataset from our pipeline
DEFAULT_CHOICE, UPLOAD_CHOICE = "Default dataset", "Upload CSV"

BACKGROUND, CARD, LINE = "#0D0D0D", "#181818", "#2B2B2B"
TEXT, MUTED = "#F2F2F2", "#A3A3A3"
CRIMSON, TEAL, GREY, AMBER = "#E63946", "#2A9D8F", "#8D99AE", "#F4A261"

st.set_page_config(page_title="FairWheels · Used Car Fair Price Checker",
                   layout="wide", initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ styling
STYLE = """
<style>
:root { color-scheme: dark; --bg:#0D0D0D; --card:#181818; --line:#2B2B2B;
        --text:#F2F2F2; --muted:#A3A3A3; --crimson:#E63946; --teal:#2A9D8F;
        --grey:#8D99AE; --ease:cubic-bezier(.2,.8,.2,1); }
.stApp { background: var(--bg); color: var(--text); font-variant-numeric: tabular-nums; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none; }
footer { visibility: hidden; }
.block-container { max-width: 1180px; padding: 1.5rem 1.5rem 4rem; }
h1, h2, h3 { text-wrap: balance; letter-spacing: -0.01em; }
.stApp :focus-visible { outline: 2px solid var(--crimson); outline-offset: 2px; }

/* navigation tabs */
[data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--line); }
[data-baseweb="tab"] { height: 3rem; padding: 0 1rem; font-size: 1rem;
                       touch-action: manipulation; }
[data-baseweb="tab-highlight"] { background: var(--crimson); height: 2px; }

/* buttons */
.stButton > button, [data-testid="stFormSubmitButton"] > button,
[data-testid="stDownloadButton"] > button {
  min-height: 2.75rem; padding: 0 1.4rem; border-radius: 999px;
  border: 1px solid var(--line); background: var(--card); color: var(--text);
  touch-action: manipulation;
  transition: transform .2s var(--ease), background-color .2s var(--ease),
              border-color .2s var(--ease); }
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stDownloadButton"] > button:hover { border-color: #5A5A5A; background: #222; }
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active,
[data-testid="stDownloadButton"] > button:active { transform: scale(.98); }
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
.stButton > button[kind="primary"] { background: var(--crimson); border-color: var(--crimson); color: #fff; }
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover,
.stButton > button[kind="primary"]:hover { background: #F04E5B; border-color: #F04E5B; }

/* forms and inputs */
[data-testid="stForm"] { background: var(--card); border: 1px solid var(--line);
                         border-radius: 16px; padding: 1.25rem; }
[data-baseweb="input"], [data-baseweb="select"] > div { background: #121212; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px;
                             background: var(--card); }
[data-testid="stMetric"] { background: var(--card); padding: 14px 16px;
                           border-radius: 12px; border: 1px solid var(--line); }
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .9rem; }

/* brand row */
.fw-brand { display: flex; justify-content: space-between; align-items: baseline;
            flex-wrap: wrap; gap: .25rem 1rem; padding: .25rem 0 1rem; }
.fw-brand b { font-size: 1.6rem; letter-spacing: -0.02em; }
.fw-brand span { color: var(--muted); font-size: .95rem; }

/* overview */
.fw-title { font-size: clamp(2.3rem, 5vw, 3.7rem); line-height: 1.05; font-weight: 600;
            letter-spacing: -0.025em; margin: 1.5rem 0 1rem; text-wrap: balance; }
.stApp .fw-lede { color: var(--muted); font-size: 1.2rem !important; line-height: 1.55; max-width: 34rem;
           text-wrap: pretty; margin: 0; }
.fw-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
            gap: 1.25rem 1.5rem; margin: 2.5rem 0 0; }
.fw-stats dt, .fw-figures dt, .fw-facts dt { color: var(--muted); font-size: .88rem; }
.fw-stats dd { margin: .15rem 0 0; font-size: 1.7rem; font-weight: 600; }
.fw-section { margin-top: 4rem; scroll-margin-top: 1rem; }
.fw-h2 { font-size: 1.75rem; font-weight: 600; margin: 0 0 .4rem; text-wrap: balance; }
.fw-sub { color: var(--muted); max-width: 40rem; margin: 0 0 1.5rem; text-wrap: pretty; }

/* the 3D sample card */
.st-key-herostage { perspective: 1400px; }
.st-key-herocard { background: var(--card); border: 1px solid var(--line);
  border-radius: 20px; padding: 1.5rem; transform-origin: 50% 50%;
  box-shadow: 0 40px 70px -30px rgba(0,0,0,.9);
  transform: rotateY(-6deg) rotateX(3deg);
  animation: fw-enter .9s var(--ease) both;
  transition: transform .5s var(--ease); }
.st-key-herocard:hover, .st-key-herocard:focus-within {
  transform: rotateY(0) rotateX(0) translateY(-4px); }
@keyframes fw-enter { from { opacity: 0; transform: rotateY(-22deg) rotateX(8deg) translateY(24px); } }
.fw-cap { color: var(--muted); font-size: .92rem; margin: 0 0 .5rem; }

/* verdict */
.stApp .fw-verdict { font-size: 2.4rem !important; font-weight: 600; line-height: 1.1 !important; margin: .25rem 0 0; }
.stApp .fw-line { color: var(--muted); margin: .4rem 0 0; }
.is-under { color: var(--teal); } .is-fair { color: #C3CAD9; } .is-over { color: var(--crimson); }
.fw-scale { margin-top: .75rem; }
.fw-track { position: relative; display: flex; height: 10px; margin-top: 2.2rem; }
.fw-track i { display: block; height: 100%; }
.fw-track i.is-under { background: var(--teal); border-radius: 99px 0 0 99px; }
.fw-track i.is-fair { background: var(--grey); }
.fw-track i.is-over { background: var(--crimson); border-radius: 0 99px 99px 0; }
.fw-pin { position: absolute; left: var(--at); top: -9px; width: 3px; height: 28px;
          background: var(--text); border-radius: 2px; transform: translateX(-50%);
          animation: fw-drop .5s var(--ease) both; }
.fw-pin b { position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%);
            margin-bottom: 4px; font-size: .9rem; white-space: nowrap; }
@keyframes fw-drop { from { opacity: 0; transform: translate(-50%, -10px); } }
.fw-zones { display: flex; margin-top: .65rem; font-size: .92rem; }
.fw-zones span { display: block; padding-right: .25rem; }
.fw-zones span:nth-child(2) { text-align: center; }
.fw-zones span:nth-child(3) { text-align: right; padding: 0 0 0 .25rem; }
.fw-zones small { display: block; color: var(--muted); }
.fw-figures { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
              gap: 1rem 1.5rem; margin: 1.5rem 0 0; }
.fw-figures dd { margin: .1rem 0 0; font-size: 1.45rem; font-weight: 600; }

/* price drivers */
.fw-bars { list-style: none; margin: 0; padding: 0; display: grid; gap: 1rem; }
.fw-bars li { display: grid; grid-template-columns: minmax(8rem, 13rem) 1fr 4rem;
              gap: 1rem; align-items: center; }
.fw-bars small { display: block; color: var(--muted); }
.fw-bar { height: 10px; background: #232323; border-radius: 99px; overflow: hidden; }
.fw-bar i { display: block; height: 100%; background: var(--crimson); width: var(--w);
            transform-origin: left; animation: fw-grow .8s var(--ease) both; }
@keyframes fw-grow { from { transform: scaleX(0); } }
.fw-val { text-align: right; font-weight: 600; }
@media (max-width: 640px) { .fw-bars li { grid-template-columns: 1fr 3.5rem; }
  .fw-bar { grid-column: 1 / -1; grid-row: 2; } }

/* facts, reasons, table, empty state */
.fw-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            gap: 1.25rem 2rem; margin: 0; }
.fw-facts dd { margin: .15rem 0 0; }
.fw-reasons { margin: .5rem 0 0; padding-left: 1.2rem; line-height: 1.6; }
.fw-reasons li { margin-bottom: .35rem; }
.fw-tablewrap { overflow-x: auto; margin-top: .5rem; }
.fw-table { width: 100%; border-collapse: collapse; }
.fw-table caption { text-align: left; font-weight: 600; padding-bottom: .5rem; }
.fw-table th { text-align: left; color: var(--muted); font-weight: 500; font-size: .88rem;
               padding: .5rem .75rem; border-bottom: 1px solid var(--line); white-space: nowrap; }
.fw-table td { padding: .7rem .75rem; border-bottom: 1px solid #202020; white-space: nowrap; }
.fw-table .num { text-align: right; }
.fw-empty { border: 1px dashed #3A3A3A; border-radius: 16px; padding: 2rem; color: var(--muted); }
.fw-empty b { color: var(--text); display: block; font-size: 1.2rem; margin-bottom: .4rem; }
.fw-foot { margin-top: 4rem; padding-top: 1.5rem; border-top: 1px solid var(--line);
           color: var(--muted); font-size: .92rem; display: grid; gap: .35rem; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .st-key-herocard { transform: none; } }
@media (max-width: 860px) { .st-key-herocard { transform: none; } }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": "#3A3A3A",
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#262626", "grid.linewidth": 0.6,
    "legend.facecolor": BACKGROUND, "legend.edgecolor": "#3A3A3A",
})


# ------------------------------------------------------------------ helpers
def render(markup, place=st):
    """Show HTML. The lines are joined so Markdown never turns indented HTML into code."""
    place.markdown("".join(line.strip() for line in markup.strip().splitlines()),
                   unsafe_allow_html=True)


def new_chart(title, x_label, y_label):
    """An empty chart that already has a title and axis labels."""
    figure, axes = plt.subplots(figsize=(7, 4.2))
    axes.set_title(title, loc="left", fontsize=12)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.set_axisbelow(True)                  # gridlines go behind the bars
    return figure, axes


def show(figure, place=st):
    figure.tight_layout()
    place.pyplot(figure)
    plt.close(figure)


def verdict_class(verdict):
    return {"Underpriced": "is-under", "Fair": "is-fair", "Overpriced": "is-over"}[verdict]


def verdict_sentence(verdict, difference):
    amount = f"{abs(difference):.0f}%"
    if verdict == "Fair":
        return f"The asking price is {amount} {'above' if difference > 0 else 'below'} the fair price, inside the ±{views.THRESHOLD}% band."
    side = "above" if difference > 0 else "below"
    return f"The asking price is {amount} {side} the predicted fair price."


def scale_html(difference=None):
    """The Underpriced / Fair / Overpriced scale. With a number it also shows a marker."""
    under, over = views.scale_cuts()
    limit = views.THRESHOLD
    pin = ""
    label = f"Verdict scale. Fair is within ±{limit}% of the predicted price."
    if difference is not None:
        at = min(97, max(3, views.scale_position(difference)))
        text = views.signed_percent(difference)
        pin = f'<span class="fw-pin" style="--at:{at}%"><b>{text}</b></span>'
        label = f"Verdict scale. The asking price is {text} against the fair price."
    return f"""
<div class="fw-scale" role="img" aria-label="{label}">
<div class="fw-track"><i class="is-under" style="width:{under}%"></i><i class="is-fair" style="width:{over - under}%"></i><i class="is-over" style="width:{100 - over}%"></i>{pin}</div>
<div class="fw-zones" aria-hidden="true"><span style="width:{under}%">Underpriced<small>below −{limit}%</small></span><span style="width:{over - under}%">Fair<small>within ±{limit}%</small></span><span style="width:{100 - over}%">Overpriced<small>above +{limit}%</small></span></div>
</div>"""


def figures_html(items):
    """items: list of (label, value). Labels and values sit together."""
    cells = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
                    for label, value in items)
    return f'<dl class="fw-figures">{cells}</dl>'


@st.cache_resource(show_spinner="Preparing the data and training the model…")
def load_default():
    """Run the whole backend once on the cleaned dataset; Streamlit remembers it."""
    if not DEFAULT_FILE.exists():
        raise FileNotFoundError(
            "cleaned_cars.csv is missing. Put it in the project folder, "
            "or upload a CSV in the Market tab.")
    return prepare(DEFAULT_FILE)


@st.cache_resource(show_spinner="Cleaning your file and training the model…", max_entries=2)
def load_upload(content, name):
    """Same, for an uploaded file."""
    file = io.BytesIO(content)
    file.name = name                          # the loader checks the file name
    return prepare(file)


# ------------------------------------------------------------------ data source
# The Data Source panel sits in the Market tab, but the choice is read here,
# before anything is drawn, through session_state.
choice = st.session_state.get("data_choice", DEFAULT_CHOICE)
upload = st.session_state.get("csv_upload") if choice == UPLOAD_CHOICE else None
upload_error, result, using_upload = None, None, False

if upload is not None:
    try:
        result, using_upload = load_upload(upload.getvalue(), upload.name), True
    except Exception as error:
        upload_error = str(error)
if result is None:
    try:
        result = load_default()
    except Exception as error:
        st.error(f"The default dataset could not be loaded: {error}")
        st.stop()

data = result["cleaned_data"]
scores = result["model_evaluation"]
predictor = result["model"]
source_key = upload.name if using_upload else "default"

render(f"""
<header class="fw-brand"><b translate="no">FairWheels</b>
<span>{result['raw_rows']:,}&nbsp;listings · 2023&nbsp;market snapshot</span></header>""")

overview, check, budget, market, model_tab = st.tabs(
    ["Overview", "Price Check", "Budget Finder", "Market", "Model"])

# ================================================================== Overview
with overview:
    left, right = st.columns([1.05, 1], gap="large")
    stats = views.overview_stats(data)

    with left:
        render(f"""
<h1 class="fw-title">Is That Used Car Priced Fairly?</h1>
<p class="fw-lede">FairWheels predicts what a used car should sell for in Pakistan, then tells you whether the asking price is fair, high or low, and why.</p>
<dl class="fw-stats">
<div><dt>Listings analysed</dt><dd>{result['raw_rows']:,}</dd></div>
<div><dt>Makes covered</dt><dd>{stats['makes']}</dd></div>
<div><dt>Model fit (R²)</dt><dd>{scores['R2']:.2f}</dd></div>
<div><dt>Fair-price band</dt><dd>±{views.THRESHOLD}%</dd></div>
</dl>""")

    with right:
        demo_car, demo_fair = result["demo"]
        with st.container(key="herostage"):
            with st.container(key="herocard"):
                render(f'<p class="fw-cap">Live sample · {escape(demo_car["make"])} '
                       f'{escape(demo_car["model"])}, {demo_car["year"]}, typical specs</p>')
                slot = st.container()
                pct = st.slider("Asking price vs. fair price", -40, 40, 22,
                                format="%d%%", key="hero_pct",
                                help="Drag to see how the verdict changes.")
                asking_demo = demo_fair * (1 + pct / 100)
                verdict, diff = views.verdict_for(asking_demo, demo_fair)
                with slot:
                    render(f"""
<p class="fw-verdict {verdict_class(verdict)}" aria-live="polite">{verdict}</p>
<p class="fw-line">{verdict_sentence(verdict, diff)}</p>
{scale_html(diff)}
{figures_html([("Fair price", views.million(demo_fair)), ("Asking price", views.million(asking_demo)), ("Difference", views.signed_percent(diff))])}""")

    drivers = views.price_drivers(predictor)
    items = "".join(f"""<li><span>{escape(row['label'])}<small>{escape(row['detail'])}</small></span>
<span class="fw-bar" aria-hidden="true"><i style="--w:{row['share']:.1f}%"></i></span>
<span class="fw-val">{row['share']:.1f}%</span></li>""" for row in drivers)
    render(f"""
<section class="fw-section" aria-labelledby="drivers">
<h2 class="fw-h2" id="drivers">What Moves a Price</h2>
<p class="fw-sub">Share of the model’s decision that comes from each detail you enter. The rest comes from details the form leaves out, such as body type and colour.</p>
<ul class="fw-bars">{items}</ul></section>""")

    render(f"""
<section class="fw-section" aria-labelledby="rule">
<h2 class="fw-h2" id="rule">How the Verdict Works</h2>
<p class="fw-sub">The asking price is compared with the model’s predicted fair price. Anything within ±{views.THRESHOLD}% is Fair. On test cars the model’s average error is about {views.error_percent(scores, data):.0f}% of the median price, so a small gap is not a reason to walk away.</p>
{scale_html()}</section>
<section class="fw-section" aria-labelledby="facts">
<h2 class="fw-h2" id="facts">Data &amp; Method</h2>
<dl class="fw-facts">
<div><dt>Data</dt><dd>PakWheels listings, 2023</dd></div>
<div><dt>Model</dt><dd>Random Forest on log(price)</dd></div>
<div><dt>Compared with</dt><dd>A median-price baseline</dd></div>
<div><dt>Licence</dt><dd>CC BY-SA 4.0 · Kaggle</dd></div>
</dl></section>""")

# ================================================================== Price Check
with check:
    form_col, result_col = st.columns([5, 7], gap="large")

    with form_col:
        st.subheader("Car Details")
        car_make = st.selectbox("Car make", views.checker_options(data)["makes"])
        lists = views.checker_options(data, car_make)
        car_model = st.selectbox("Car model", lists["models"])
        usual = views.typical_car(data, car_make, car_model)

        with st.form("car_form", border=False):
            year = st.number_input("Year", 1950, 2023, min(max(usual["year"], 1950), 2023))
            engine = st.number_input("Engine (cc)", 600, 8000,
                                     min(max(usual["engine"], 600), 8000))
            mileage = st.number_input("Mileage (km)", 0, 5_000_000,
                                      min(max(usual["mileage"], 0), 5_000_000), step=1000)
            city = st.selectbox("City", lists["cities"],
                                index=lists["cities"].index(usual["city"]))
            transmission = st.radio(
                "Transmission", lists["transmissions"], horizontal=True,
                index=lists["transmissions"].index(usual["transmission"]))
            asking = st.number_input("Seller’s asking price (PKR)", min_value=0,
                                     value=None, step=50_000,
                                     placeholder="Example: 3200000…")
            pressed = st.form_submit_button("Check This Price", type="primary")

        if pressed and not asking:
            st.warning("Enter the seller’s asking price, then select Check This Price.")
        elif pressed:
            car = {"make": car_make, "model": car_model, "year": int(year),
                   "engine": int(engine), "mileage": int(mileage),
                   "city": city, "transmission": transmission}
            answer = views.check_deal(data, predictor, car, asking, result["scaler"])
            # kept in session_state so the result stays after a download click
            st.session_state["last"] = {"source": source_key, "car": car,
                                        "asking": asking, "answer": answer}
            history = st.session_state.setdefault("history", [])
            history.insert(0, {
                "Car": f"{car_make} {car_model} {int(year)}",
                "Asking": views.million(asking),
                "Fair price": views.million(answer["fair_price"]),
                "Verdict": f"{answer['verdict']} ({views.signed_percent(answer['difference'])})"})
            del history[8:]

    with result_col:
        last = st.session_state.get("last")
        if not last or last["source"] != source_key:
            render("""
<div class="fw-empty"><b>Your verdict appears here</b>
Choose the car, enter the seller’s asking price and select Check This Price. You get a fair price, a likely range, the reasons and three similar listings.</div>""")
        else:
            answer, car, asking = last["answer"], last["car"], last["asking"]
            band_low, band_high = views.price_band(answer["fair_price"])
            verdict, diff = answer["verdict"], answer["difference"]
            reasons = "".join(f"<li>{escape(text)}</li>" for text in answer["reasons"])
            render(f"""
<section aria-label="Price check result">
<p class="fw-cap">{escape(car['make'])} {escape(car['model'])}, {car['year']} · {car['mileage']:,}&nbsp;km · {escape(car['city'])}</p>
<p class="fw-verdict {verdict_class(verdict)}" aria-live="polite">{verdict}</p>
<p class="fw-line">{verdict_sentence(verdict, diff)}</p>
{scale_html(diff)}
{figures_html([
    ("Fair price", views.million(answer["fair_price"])),
    ("Fair band (±15%)", f"{band_low / 1e6:.2f}–{band_high / 1e6:.2f}M"),
    ("Likely range (80%)", f"{answer['likely_low'] / 1e6:.2f}–{answer['likely_high'] / 1e6:.2f}M"),
    ("Asking price", views.million(asking)),
    ("Difference", views.signed_percent(diff, 1))])}
<h3 style="margin-top:2rem">Why</h3>
<ul class="fw-reasons">{reasons}</ul></section>""")
            st.caption(f"On test cars the model’s average error is about "
                       f"{views.error_percent(scores, data):.0f}% of the median price. "
                       f"{views.DISCLAIMER}")

            if answer["similar_prices"]:
                figure, axes = new_chart("Where Your Price Sits", "Price (PKR million)",
                                         "Similar listings")
                axes.hist(answer["similar_prices"], bins=25, color=GREY,
                          label="Similar listings")
                axes.axvspan(band_low / 1e6, band_high / 1e6, color=CRIMSON, alpha=0.15,
                             label=f"Fair band (±{views.THRESHOLD}%)")
                axes.axvline(answer["fair_price"] / 1e6, color=CRIMSON, linewidth=2,
                             label="Predicted fair price")
                axes.axvline(asking / 1e6, color=AMBER, linestyle="--", linewidth=2,
                             label="Asking price")
                axes.legend(fontsize=8)
                show(figure)

            years, medians = views.depreciation(data, car["make"], car["model"])
            if len(years) >= 2:
                figure, axes = new_chart(f"How the {car['model']} Holds Its Value",
                                         "Model year", "Median price (PKR million)")
                axes.plot(years, medians, color=GREY, marker="o", label="Median price")
                axes.scatter([car["year"]], [answer["fair_price"] / 1e6], color=CRIMSON,
                             s=70, zorder=3, label="Fair price for your car")
                axes.legend(fontsize=8)
                show(figure)

            rows = "".join(f"""<tr><td>{escape(str(ad['make']))} {escape(str(ad['model']))}</td>
<td class="num">{ad['year']}</td><td class="num">{views.million(ad['price'])}</td>
<td class="num">{ad['mileage']:,}&nbsp;km</td><td>{escape(str(ad['transmission']))}</td>
<td>{escape(str(ad['city']))}</td></tr>""" for ad in answer["similar"])
            if rows:
                render(f"""
<div class="fw-tablewrap"><table class="fw-table"><caption>Similar Listings</caption>
<thead><tr><th>Car</th><th class="num">Year</th><th class="num">Price</th><th class="num">Mileage</th><th>Transmission</th><th>City</th></tr></thead>
<tbody>{rows}</tbody></table></div>""")
            else:
                st.write("No similar listings were found for this make and model.")

            st.download_button("Download This Price Check",
                               views.verdict_report(car, asking, answer),
                               "fairwheels_price_check.txt", "text/plain")

        history = st.session_state.get("history")
        if history:
            with st.expander("Recent Checks"):
                st.table(history)

# ================================================================== Budget Finder
with budget:
    st.subheader("Budget Finder")
    st.write("Enter what you can spend. FairWheels lists the car models that "
             f"typically sell within ±{views.THRESHOLD}% of that amount, most listed first.")
    one, two = st.columns(2)
    amount = one.number_input("Budget (PKR)", min_value=100_000, max_value=100_000_000,
                              value=3_000_000, step=100_000)
    wanted_make = two.selectbox("Make", ["All makes"] + views.checker_options(data)["makes"],
                                key="budget_make")
    rows, total = views.budget_matches(data, amount, wanted_make)
    if not rows:
        render("""
<div class="fw-empty"><b>No models match this budget</b>
Raise the budget, or set Make to All makes.</div>""")
    else:
        st.markdown(f"**{total} models** typically sell between "
                    f"{views.million(views.price_band(amount)[0])} and "
                    f"{views.million(views.price_band(amount)[1])}. "
                    f"Showing the {len(rows)} most listed.")
        st.dataframe(rows, hide_index=True)

# ================================================================== Market
with market:
    st.subheader("Market Explorer")
    with st.expander("Data Source", expanded=bool(upload_error)):
        st.radio("Dataset", [DEFAULT_CHOICE, UPLOAD_CHOICE], key="data_choice",
                 horizontal=True)
        st.file_uploader("CSV file", type=["csv"], key="csv_upload",
                         help="The file needs the same 14 columns as the default dataset.")
        if upload_error:
            st.error(f"{upload_error} Check that the file is a .csv with all 14 columns, "
                     "then upload it again. The default dataset is shown meanwhile.")
        elif st.session_state.get("data_choice") == UPLOAD_CHOICE and not using_upload:
            st.info("Choose a CSV file to switch. The default dataset is shown meanwhile.")
        st.caption(f"{result['raw_rows']:,} rows · {len(data.columns)} columns loaded from "
                   f"{upload.name if using_upload else 'the default dataset'}.")

    options = views.filter_options(data)
    c1, c2, c3 = st.columns([1, 1, 1])
    make = c1.selectbox("Make", ["All makes"] + options["makes"], key="market_make")
    years = c2.slider("Model year", options["year_low"], options["year_high"],
                      (options["year_low"], options["year_high"]))
    max_mileage = c3.slider("Max mileage (km)", 0, options["mileage_high"],
                            options["mileage_high"])
    t1, t2 = st.columns(2)
    log_scale = t1.checkbox("Log-scale price")
    remove_outliers = t2.checkbox("Exclude price outliers", value=True)
    shown = views.filter_data(data, make, years, max_mileage, remove_outliers)
    st.write(f"**{len(shown):,}** listings match these filters.")

    if shown.empty:
        render("""
<div class="fw-empty"><b>No listings match</b>
Widen the year range or raise the mileage limit.</div>""")
    else:
        left, right = st.columns(2)
        scale = "log" if log_scale else "linear"

        prices = [p / 1_000_000 for p in views.price_values(shown)]
        figure, axes = new_chart("Price Distribution", "Price (PKR million)", "Listings")
        bins = 40
        if log_scale:                         # equal-looking bars on a log axis
            low_p, high_p = min(prices), max(prices)
            high_p = max(high_p, low_p * 1.01)
            bins = [low_p * (high_p / low_p) ** (i / 40) for i in range(41)]
            bins[-1] = max(prices + [bins[-1]])
        axes.hist(prices, bins=bins, color=CRIMSON, label="Listings")
        axes.set_xscale(scale)
        axes.legend()
        show(figure, left)

        names, averages = views.average_price_by_make(shown)
        figure, axes = new_chart("Average Price by Make", "Average price (PKR million)", "Make")
        axes.barh(names, averages, color=CRIMSON, label="Average price")
        axes.set_xscale(scale)
        axes.legend(loc="lower right")
        show(figure, right)

        figure, axes = new_chart("Price vs. Mileage", "Mileage (1,000 km)", "Price (PKR million)")
        colours = [CRIMSON, GREY, AMBER]
        for number, (name, (km, price)) in enumerate(views.scatter_points(shown).items()):
            axes.scatter(km, price, s=8, alpha=0.5, label=name, color=colours[number % 3])
        axes.set_yscale(scale)
        axes.legend(title="Transmission")
        show(figure, left)

        model_years, means, medians = views.price_by_year(shown)
        figure, axes = new_chart("Average Price by Year", "Model year", "Price (PKR million)")
        axes.plot(model_years, means, color=CRIMSON, marker="o", label="Mean")
        axes.plot(model_years, medians, color=GREY, linestyle="--", label="Median")
        axes.set_yscale(scale)
        axes.legend()
        show(figure, right)

        fuels, groups = views.price_by_fuel(shown)
        figure, axes = new_chart("Price by Fuel Type", "Fuel type", "Price (PKR million)")
        boxes = axes.boxplot(groups, patch_artist=True, boxprops={"facecolor": CRIMSON},
                             medianprops={"color": TEXT}, whiskerprops={"color": MUTED},
                             capprops={"color": MUTED},
                             flierprops={"markeredgecolor": MUTED, "markersize": 3})
        axes.set_xticks(range(1, len(fuels) + 1), fuels)
        axes.set_yscale(scale)
        axes.legend([boxes["boxes"][0], boxes["medians"][0]],
                    ["Middle 50% of prices", "Median"])
        show(figure, left)

        cities, city_prices = views.price_by_city(shown)
        figure, axes = new_chart("Median Price by City", "Median price (PKR million)", "City")
        axes.barh(cities, city_prices, color=GREY, label="Median price")
        axes.set_xscale(scale)
        axes.legend(loc="lower right")
        show(figure, right)

    with st.expander("Descriptive Statistics & Correlation"):
        st.dataframe(result["statistics"])
        st.dataframe(result["correlation"])

    st.subheader("Export")
    e1, e2 = st.columns(2)
    e1.download_button("Download Cleaned CSV", views.csv_bytes(data),
                       "fairwheels_cleaned.csv", "text/csv")
    e2.download_button("Download Summary Report", views.summary_report(result, shown),
                       "fairwheels_report.txt", "text/plain")

# ================================================================== Model
with model_tab:
    st.subheader("Model Performance")
    st.caption("Random Forest trained on log(price) · 80/20 train/test split")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (PKR)", f"{scores['MAE']:,.0f}")
    m2.metric("R² on test set", f"{scores['R2']:.3f}")
    m3.metric("Median baseline MAE (PKR)", f"{scores['Baseline MAE']:,.0f}")
    render(f"""
<dl class="fw-facts" style="margin:1.5rem 0 2.25rem">
<div><dt>MAE</dt><dd>On average, a prediction misses the real price by this many rupees.</dd></div>
<div><dt>R²</dt><dd>The share of price differences the model explains. 1.00 is perfect.</dd></div>
<div><dt>Median baseline</dt><dd>Guessing the median price for every car. The model has to beat it.</dd></div>
<div><dt>Data split</dt><dd>{scores['Training rows']:,} listings to learn from, {scores['Testing rows']:,} held back to test.</dd></div>
</dl>""")

    left, right = st.columns(2)
    figure, axes = new_chart("Test Error (Lower Is Better)", "Method", "MAE (PKR)")
    axes.bar(["Median baseline"], [scores["Baseline MAE"]], color=GREY, label="Median baseline")
    axes.bar(["Random Forest"], [scores["MAE"]], color=CRIMSON, label="Random Forest")
    axes.legend()
    show(figure, left)

    names, importance = views.importance_table(predictor)
    figure, axes = new_chart("What the Model Relies On", "Importance (%)", "Car detail")
    axes.barh(names, importance, color=CRIMSON, label="Importance")
    axes.legend(loc="lower right")
    show(figure, right)

    st.subheader("Where the Model Is Weak")
    st.write("Rare makes have few examples to learn from. For very expensive cars, the "
             "same percentage error means a large rupee error. The model is also "
             "trained without the top 1% of prices.")
    st.write(f"Overall, the average error is about "
             f"{views.error_percent(scores, data):.0f}% of the median price.")

render(f"""
<footer class="fw-foot">
<span>{views.DISCLAIMER}</span>
<span>Data: Pakistan Used Car Prices 2023 by talhabarkaatahmad on Kaggle, scraped from PakWheels.com · CC BY-SA 4.0</span>
<span>Adan Muskan · Wafa Zahra · Sabra Batool — Fatima Jinnah Women University, BS Robotics &amp; AI</span>
</footer>""")
