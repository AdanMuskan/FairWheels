<h1 align="center">FairWheels</h1>
<p align="center"><b>Is that used car priced fairly?</b><br>
Predicts a fair market price for used cars in Pakistan, compares it with the asking price, and explains the verdict.</p>

<!-- Add your live Streamlit link here, for example: [Open the app](https://your-app.streamlit.app) -->

<p align="center">
  <img src="reports/screenshots/overview.png" alt="FairWheels overview: a live sample verdict with a draggable asking price" width="900">
</p>

## What it does

You enter a car's make, model, year, mileage, engine, city, transmission and the seller's asking price. FairWheels answers in seconds:

- **A verdict.** Underpriced, Fair or Overpriced, using a ±15% band around the predicted price.
- **A fair price and a likely range.** The range comes from the spread of the 100 trees in the model.
- **Reasons.** Taken from listings of the same make and model.
- **Three similar listings.** Ranked by closeness in year, mileage, engine and transmission.
- **Context.** A chart of where the asking price sits among similar listings, and how that model holds its value year by year.

Beyond the checker:

| Tab | What you get |
|---|---|
| **Overview** | A live sample you can drag, what moves a price, how the verdict works |
| **Price Check** | The checker above, a downloadable report, and your recent checks |
| **Budget Finder** | Enter a budget and see which models typically sell in that range |
| **Market** | Six charts with filters (make, year, mileage, log scale, outliers), data source, downloads |
| **Model** | MAE, R², median-baseline comparison, what the model relies on, where it is weak |

<p align="center">
  <img src="reports/screenshots/price-check.png" alt="Price Check result with verdict scale, fair price, reasons, charts and similar listings" width="900">
</p>

## Results

Measured on the bundled cleaned dataset (76,917 listings, 80/20 split, `random_state=42`):

| Metric | Random Forest | Median baseline |
|---|---|---|
| Mean absolute error | about PKR 296,000 | about PKR 2,034,000 |
| R² on the test set | 0.95 | n/a |

The model's average error is about 11% of the median price. It is weakest on rare makes and very expensive cars, and it is trained without the top 1% of prices.

## How it is built

```mermaid
flowchart LR
  A[cleaned_cars.csv or an uploaded CSV] --> B[loader.py<br>validate the file]
  B --> C[cleaning.py<br>clean the data]
  C --> D[analysis.py<br>statistics, correlation, outliers]
  C --> E[model.py<br>Random Forest on log price]
  E --> F[predictor.py<br>predict, range, importances]
  D --> G[service.py]
  F --> G
  G --> H[views.py<br>prepare data for the screen]
  H --> I[app.py<br>Streamlit]
```

The screen only displays. Every filter, average and comparison is done in `core/`.

### Lab 14 requirements

| Requirement | Where |
|---|---|
| B1 classes, inheritance or composition | `Dataset`, `Cleaner`, `CarCleaner(Cleaner)`, `Analyzer`, `PriceModel`, `FairPricePredictor(PriceModel)` |
| B2 loading with validation | `core/loader.py` (file type, empty file, required columns) |
| B3 cleaning, encoding, scaling | `core/cleaning.py`. The `Scaler` puts year, mileage and engine on one scale for the closest-listings search. The `Encoder` class is available and tested; the Random Forest itself uses one-hot columns |
| B4 statistics, correlation, outliers | `core/analysis.py` |
| B5 pipeline | `core/pipeline.py` (`run_pipeline`) and `core/service.py` (the same steps, keeping the trained predictor for the screen) |
| B6 scikit-learn model | `core/model.py`: split, fit, predict, MAE and R² |
| B7 exceptions and logging | `DataLoadError`, `app.log`, modular files |
| F1 Streamlit interface | `app.py` |
| F2 upload or default dataset | Market tab, Data Source panel |
| F3 four or more chart types | Histogram, bar, scatter, line, box plot, plus extra charts, all with titles, axis labels and legends |
| F4 interactive controls | Drag-to-reveal slider, selectors, sliders, checkboxes |
| F5 model results with metric | Model tab |
| F6 downloads | Cleaned CSV, summary report, price-check report |

## Run it

```bash
git clone https://github.com/AdanMuskan/FairWheels
cd FairWheels
python -m venv venv
venv\Scripts\activate            # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first load cleans the data and trains the model, which takes about a minute. After that, the app is responsive.

```bash
python -m pytest                 # run the tests
```

## Project structure

```
app.py                 Streamlit screen
cleaned_cars.csv       Default dataset (output of the cleaning pipeline)
core/
  loader.py            Loading and validation
  cleaning.py          Cleaning, encoding, scaling
  analysis.py          Statistics, correlation, outliers
  model.py             Random Forest price model
  pipeline.py          End-to-end pipeline
  predictor.py         predict(), predict_range(), importances()
  service.py           Runs the steps for the screen
  views.py             Prepares data for the screen
tests/                 Unit tests
reports/screenshots/   Screenshots used in this README
```

## Data

[Pakistan Used Car Prices 2023](https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023) by talhabarkaatahmad on Kaggle, scraped from PakWheels.com. Licence CC BY-SA 4.0.

Prices come from 2023 listings and may differ from today's market. FairWheels is an estimate to support a decision, not a valuation.

## Team

Fatima Jinnah Women University, BS Robotics and AI, Programming for AI.

| Member | Work |
|---|---|
| Sabra Batool | Loading, validation and cleaning |
| Wafa Zahra | Analysis, model and pipeline |
| Adan Muskan | Streamlit frontend, predictor, service and views |

## AI declaration

An AI assistant (Claude, by Anthropic) helped write `app.py`, `core/views.py`, `core/predictor.py`, `core/service.py`, `tests/test_views.py` and this README. Sabra and Wafa: add your own declaration here if you used AI tools for your modules.
