<h1 align="center">FairWheels</h1>
<p align="center">
  <b>Smart Used Car Valuation & Market Explorer for Pakistan</b><br>
  Predicts fair market values, evaluates seller asking prices with data-backed reasoning, and compares comparable listings in seconds.
</p>

<p align="center">
  <a href="https://streamlit.app"><b>Launch Live Web App</b></a> •
  <a href="#-website-walkthrough--screenshots"><b>Screenshots</b></a> •
  <a href="#-system-architecture"><b>Architecture</b></a> •
  <a href="#-team-members--contributions"><b>Team Credits</b></a>
</p>

<p align="center">
  <img src="assets/overview.png" alt="FairWheels Overview Dashboard" width="900">
</p>

---

## 🌐 Live Access

Use FairWheels directly in any browser without installing anything locally:
* **Live App:** [https://streamlit.app](https://streamlit.app)

---

## 🎯 Project Purpose & Key Capabilities

Buying or selling a used car in Pakistan often relies on guesswork. FairWheels solves this by training a Random Forest regressor on cleaned market listings (`76,917` vehicles) and returning clear, explainable guidance:
* **Instant Price Verdict:** Labels an asking price as **Underpriced**, **Fair**, or **Overpriced** using a ±15% tolerance band around the predicted fair value.
* **Estimated Value & Confidence Spread:** Calculates a point estimate alongside a realistic price range derived from the spread across 100 decision trees.
* **Explainable Drivers:** Surfaces key pricing factors drawn directly from comparable vehicles of the same make and model.
* **Top 3 Comparable Listings:** Ranks the closest real market matches by model year, mileage, engine size, and transmission.
* **Visual Depreciation Context:** Shows where a seller's price lands among peer vehicles and how that model retains value across model years.

---

## 🖥️ Website Walkthrough & Screenshots

### 1. Overview
Interactive live sample check featuring a draggable asking-price slider, key value drivers, and a visual guide to how verdicts work.
<p align="center">
  <img src="assets/overview.png" alt="FairWheels Overview Tab" width="850">
</p>

### 2. Price Check
Enter make, model, year, mileage, engine capacity, city, transmission, and asking price to view the verdict gauge, comparable listings, recent history, and downloadable price-check reports.
<p align="center">
  <img src="assets/price-check.png" alt="FairWheels Price Check Tab" width="850">
</p>

### 3. Budget Finder
Specify a target budget to discover which makes and models typically trade within your price bracket.
<p align="center">
  <img src="assets/budget.png" alt="FairWheels Budget Finder Tab" width="850">
</p>

### 4. Market Analytics
Explore six interactive chart types with dynamic filters (make, year, mileage, log scale, and outlier toggles), switch or upload datasets, and export cleaned CSVs or summary reports.
<p align="center">
  <img src="assets/market.png" alt="FairWheels Market Tab" width="850">
</p>

### 5. Model Performance
Inspect test-set accuracy metrics, baseline comparisons, feature importances, and known model limitations.
<p align="center">
  <img src="assets/model.png" alt="FairWheels Model Performance Tab" width="850">
</p>

---

## 📊 Model Evaluation & Dataset

* **Dataset:** [Pakistan Used Car Prices 2023](https://kaggle.com) on Kaggle (`76,917` cleaned records, CC BY-SA 4.0 license).
* **Validation Setup:** `80/20` train-test split (`random_state=42`) trained on log-transformed prices after filtering extreme top-1% price outliers.
* **Accuracy Metrics:** Achieves an **R² score of 0.95** and a **Mean Absolute Error (MAE) of ~PKR 296,000** (roughly 11% of the median listing price), outperforming the ~PKR 2,034,000 median baseline.
* **Known Limitations:** Estimates reflect 2023 market snapshots and show higher variance on rare brands and ultra-luxury vehicles.

---

## 🏗️ System Architecture

All validation, preprocessing, statistical analysis, and ML inference are modularized inside `core/`, keeping `app.py` purely dedicated to rendering the Streamlit interface:

```mermaid
flowchart LR
  A[CSV Dataset] --> B[loader.py<br>Schema Validation]
  B --> C[cleaning.py<br>Cleaning & Scaling]
  C --> D[analysis.py<br>Stats & Outliers]
  C --> E[model.py<br>Random Forest]
  E --> F[predictor.py<br>Inference & Ranges]
  D --> G[service.py<br>App Orchestration]
  F --> G
  G --> H[views.py<br>UI Data Prep]
  H --> I[app.py<br>Streamlit Web UI]
