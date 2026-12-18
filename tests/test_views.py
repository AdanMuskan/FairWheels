"""Tests for Adan's files: views.py and predictor.py."""
import pandas as pd
import pytest

from core import views
from core.predictor import FairPricePredictor


@pytest.mark.parametrize("asking,expected", [
    (84, "Underpriced"), (85, "Fair"), (100, "Fair"), (115, "Fair"), (116, "Overpriced")])
def test_verdict_uses_the_15_percent_band(asking, expected):
    assert views.verdict_for(asking, 100)[0] == expected


def test_scale_marker_stays_inside_the_bar():
    assert views.scale_position(0) == 50
    assert views.scale_position(500) == 100
    assert views.scale_position(-500) == 0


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
    })


def test_predictor_gives_a_positive_price_and_importances():
    predictor = FairPricePredictor()
    predictor.train(make_data())
    car = {"make": "Toyota", "model": "Corolla", "year": 2018, "engine": 1300,
           "mileage": 60000, "city": "Lahore", "transmission": "Manual"}
    assert predictor.predict(car) > 0
    assert abs(sum(predictor.importances().values()) - 1) < 1e-6


def test_predictor_accepts_a_word_it_never_saw():
    predictor = FairPricePredictor()
    predictor.train(make_data())
    car = {"make": "Ferrari", "model": "F8", "year": 2018, "engine": 3900,
           "mileage": 1000, "city": "Lahore", "transmission": "Manual"}
    assert predictor.predict(car) > 0
