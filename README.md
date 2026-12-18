# FairWheels: Predicting Fair Market Prices for Used Cars in Pakistan

A Streamlit app that predicts a fair price for a used car and says whether an
asking price is underpriced, fair or overpriced (±15%).

## Dataset
Pakistan Used Car Prices 2023 by talhabarkaatahmad (Kaggle, scraped from PakWheels.com),
licence CC BY-SA 4.0.
https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023

The app loads the cleaned dataset `cleaned_cars.csv` by default, so no upload is needed. You can also upload your own CSV with the same 14 columns.

## Run
    python -m venv venv
    venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

## Tests
    python -m pytest

## Structure
    app.py            Streamlit screen (Adan)
    core/views.py     data preparation for the screen (Adan)
    core/loader.py    loading and validation (Sabra)
    core/cleaning.py  cleaning, encoding, scaling (Sabra)
    core/analysis.py  statistics, correlation, outliers (Wafa)
    core/model.py     Random Forest price model (Wafa)
    core/pipeline.py  end-to-end pipeline (Wafa)
    core/predictor.py predict() and importances() on top of Wafa's model (Adan)
    core/service.py   runs the steps for the screen (Adan)

## Note
Prices come from 2023 listings and may differ from today's market.

## AI declaration
An AI assistant (Claude) helped write app.py, core/views.py, core/predictor.py,
core/service.py and tests/test_views.py.
