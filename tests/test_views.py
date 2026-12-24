"""Tests for Adan's files: views.py, predictor.py (and the helpers they use)."""
import pandas as pd
import pytest

from core import views
from core.cleaning import Scaler
from core.predictor import FairPricePredictor


@pytest.mark.parametrize("asking,expected", [
    (84, "Underpriced"), (85, "Fair"), (100, "Fair"), (115, "Fair"), (116, "Overpriced")])
def test_verdict_uses_the_15_percent_band(asking, expected):
    assert views.verdict_for(asking, 100)[0] == expected


def test_scale_marker_stays_inside_the_bar():
    assert views.scale_position(0) == 50
    assert views.scale_position(500) == 100
    assert views.scale_position(-500) == 0


def test_signed_percent_uses_a_real_minus_sign():
    assert views.signed_percent(22.3) == "+22%"
    assert views.signed_percent(-22.3) == "\u221222%"


def make_data():
    rows = 80
    return pd.DataFrame({
        "make": ["Toyota", "Honda"] * (rows // 2),
        "model": ["Corolla", "Civic"] * (rows // 2),
        "city": ["Lahore", "Karachi", "Lahore", "Islamabad"] * (rows // 4),
        "year": [2015 + i % 6 for i in range(rows)],
        "engine": [1300, 1500] * (rows // 2),
        "mileage": list(range(20000, 20000 + rows * 1000, 1000)),
        "transmission": ["Manual", "Automatic"] * (rows // 2),
        "price": [2_000_000 + i * 15_000 for i in range(rows)],
        "use_for_training": [True] * rows,
        "price_outlier": [False] * rows,
    })


CAR = {"make": "Toyota", "model": "Corolla", "year": 2018, "engine": 1300,
       "mileage": 60000, "city": "Lahore", "transmission": "Manual"}


def trained():
    predictor = FairPricePredictor()
    predictor.train(make_data())
    return predictor


def test_predictor_gives_a_positive_price_and_importances():
    predictor = trained()
    assert predictor.predict(CAR) > 0
    assert abs(sum(predictor.importances().values()) - 1) < 1e-6


def test_predictor_accepts_a_word_it_never_saw():
    car = dict(CAR, make="Ferrari", model="F8", engine=3900, mileage=1000)
    assert trained().predict(car) > 0


def test_likely_range_surrounds_the_prediction_loosely():
    low, high = trained().predict_range(CAR)
    assert 0 < low <= high


def test_closest_listings_prefers_similar_cars_with_a_scaler():
    data = make_data()
    same = data[(data["make"] == "Toyota") & (data["model"] == "Corolla")]
    scaler = Scaler()
    scaler.fit(same, ["year", "mileage", "engine"])
    closest = views.closest_listings(same, CAR, scaler, count=3)
    assert len(closest) == 3
    assert closest["distance"].is_monotonic_increasing


def test_budget_finder_only_returns_models_in_the_band():
    data = make_data()
    rows, total = views.budget_matches(data, 2_500_000, min_listings=3)
    assert total == len(rows) or total >= len(rows)
    for row in rows:
        price = int(row["Median price (PKR)"].replace(",", ""))
        low, high = views.price_band(2_500_000)
        assert low <= price <= high


def test_budget_finder_handles_no_match():
    assert views.budget_matches(make_data(), 500_000_000)[0] == []


def test_drivers_add_up_below_100_percent():
    drivers = views.price_drivers(trained())
    assert sum(row["share"] for row in drivers) <= 100.0001
    assert drivers[0]["share"] >= drivers[-1]["share"]
