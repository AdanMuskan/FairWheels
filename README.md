<h1 align="center">FairWheels</h1>
<p align="center"><b>Is that used car priced fairly?</b><br>
An interactive machine learning web app that estimates fair market prices for used cars in Pakistan, evaluates seller asking prices, and explains the reasoning behind every verdict.</p>

<p align="center">
  <a href="https://fairwheels.streamlit.app/"><b>🌐 Launch Live App on Streamlit</b></a>
</p>

<p align="center">
  <img src="assets/overview.png" alt="FairWheels Overview Tab" width="900">
</p>

---

## 🌐 Live Access

Anyone can use FairWheels directly from any browser or mobile device without installing anything:
* **Live Website:** [https://fairwheels.streamlit.app/](https://fairwheels.streamlit.app/)

---

## 🚗 What It Does

Enter a vehicle's make, model, year, mileage, engine capacity, city, transmission, and the seller's asking price [0.1.4]. FairWheels analyzes the market and delivers:
* **Clear Price Verdict:** Classifies the listing as **Underpriced**, **Fair**, or **Overpriced** using a ±15% band around the predicted market value [0.1.4].
* **Fair Value & Confidence Range:** Generates a point estimate alongside a likely price range derived from the spread across 100 decision trees [0.1.4].
* **Data-Backed Explanations:** Highlights key pricing drivers from comparable listings of the same make and model [0.1.4].
* **Closest Comparable Listings:** Surfaces the top three most similar vehicles ranked by year, mileage, engine size, and transmission [0.1.4].
* **Visual Market Context:** Displays where the asking price sits relative to similar listings and tracks year-over-year depreciation [0.1.4].

---

## 🖥️ Website Tabs & Screenshots

### 1. Overview
Explore an interactive sample car check with a draggable asking-price slider, see which features drive vehicle value, and learn how verdicts are calculated [0.1.4].
<p align="center">
  <img src="assets/overview.png" alt="Overview Screen" width="850">
</p>

### 2. Price Check
Run a full valuation on any car, inspect comparable listings, review recent checks, and download a detailed price-check report [0.1.4].
<p align="center">
  <img src="assets/price-check.png" alt="Price Check Screen" width="850">
</p>

### 3. Budget Finder
Input your target budget to discover which car makes and models typically sell within your price range [0.1.4].
<p align="center">
  <img src="assets/budget-finder.png" alt="Budget Finder Screen" width="850">
</p>

### 4. Market Analytics
Explore six interactive charts with dynamic filters (make, model year, mileage, log scale, and outlier toggles), inspect data sources, and export cleaned CSVs or summary reports [0.1.4].
<p align="center">
  <img src="assets/market.png" alt="Market Analytics Screen" width="850">
</p>

### 5. Model Performance
Inspect evaluation metrics (MAE, R², and median-baseline comparison), feature importances, and model limitations [0.1.4].
<p align="center">
  <img src="assets/model.png" alt="Model Performance Screen" width="850">
</p>

---

## 📊 Model Performance

Evaluated on the bundled cleaned dataset (`76,917` listings, `80/20` train/test split, `random_state=42`) [0.1.4]:
* **Random Forest MAE:** ~PKR 296,000 *(vs. ~PKR 2,034,000 median baseline)* [0.1.4]
* **Test Set R² Score:** `0.95` [0.1.4]
* **Notes:** Average error is roughly 11% of the median car price [0.1.4]. Trained with the top 1% of extreme luxury outliers removed; accuracy is lower on rare makes and ultra-high-end vehicles [0.1.4].

---

## 🏗️ Architecture & Project Structure

All data validation, cleaning, statistical analysis, and model inference live inside `core/`, keeping `app.py` purely focused on the Streamlit interface [0.1.4]:

```text
FairWheels/
├── app.py                 # Streamlit UI entry point
├── cleaned_cars.csv       # Pre-cleaned default market dataset
├── requirements.txt       # Python dependencies
├── assets/                # Website screenshots used in documentation
├── core/
│   ├── loader.py          # CSV loading and schema validation
│   ├── cleaning.py        # Data cleaning, encoding, and scaling
│   ├── analysis.py        # Summary statistics, correlations, and outlier handling
│   ├── model.py           # Random Forest regressor trained on log(price)
│   ├── pipeline.py        # End-to-end processing pipeline
│   ├── predictor.py       # Price prediction, tree-spread ranges, and feature importance
│   ├── service.py         # Application service layer connecting data & model to views
│   └── views.py           # View-model formatting for Streamlit tabs
└── tests/                 # Automated unit tests
