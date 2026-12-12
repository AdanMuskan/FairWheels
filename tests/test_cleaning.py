"""Tests for cleaning.py. We build a tiny table of 8 cars with planted mistakes."""
import pandas as pd
import pytest
from core.cleaning import CarCleaner, Cleaner, Encoder, Scaler

COLUMNS = ["addref", "city", "assembly", "body", "make", "model", "year", "engine",
           "transmission", "fuel", "color", "registered", "mileage", "price"]

ROWS = [
    [1, "Lahore", None, "Sedan", "Toyota", "Corolla", 2013, 1300, "Manual", "Petrol", "Silver", "Lahore", 145000, 2870000],
    [2, "Lahore", None, "Sedan", "Toyota", "Corolla", 2013, 1300, "Manual", "Petrol", "Silver", "Lahore", 145000, 2870000],   # copy of row 1
    [3, "Karachi", "Imported", "Hatchback", "Daihatsu", "Move", 2019, 660, "Automatic", "Petrol", "Red", "Un-Registered", 123456, 3850000],  # fake mileage
    [4, "Lahore", None, None, "Honda", "City", None, 1300, "Manual", None, None, "Lahore", 110000, 2585000],   # empty boxes
    [5, "Lahore", None, "Sedan", "Honda", "Civic", 2017, 1800, "Automatic", "Petrol", "Grey", "Lahore", 86000, None],  # no price
    [6, "Islamabad", None, "SUV", "Toyota", "Land Cruiser", 2015, 15000, "Automatic", "Diesel", "White", "Islamabad", 90000, 9000000],  # engine 15000
    [7, "Lahore", None, "Sedan", "Suzuki", "Cultus", 2010, 1000, "Manual", "Petrol", "White", "Lahore", 150000, 1200000],
    [8, "Lahore", None, "Sedan", "Suzuki", "Cultus", 2012, 1000, "Manual", "Petrol", "White", "Lahore", 120000, 1500000],
]


@pytest.fixture
def cleaned():
    """Clean the tiny table once; every test below can use the result."""
    small_table = pd.DataFrame(ROWS, columns=COLUMNS)
    return CarCleaner().clean_all(small_table)


def test_no_duplicates_left(cleaned):
    columns = [c for c in cleaned.df.columns if c in COLUMNS and c != "addref"]
    assert cleaned.df.duplicated(subset=columns).sum() == 0
    assert cleaned.report["duplicates_removed"] == 1


def test_fake_mileage_is_gone(cleaned):
    assert (cleaned.df["mileage"] == 123456).sum() == 0


def test_row_without_price_is_removed(cleaned):
    assert 5 not in cleaned.df["addref"].values


def test_no_empty_boxes_left(cleaned):
    assert cleaned.df.isna().sum().sum() == 0


def test_words_are_filled(cleaned):
    row = cleaned.df[cleaned.df["addref"] == 4].iloc[0]
    assert row["body"] == "Unknown"
    assert row["assembly"] == "Local"


def test_impossible_engine_is_fixed_and_not_used_for_training(cleaned):
    row = cleaned.df[cleaned.df["addref"] == 6].iloc[0]
    assert 600 <= row["engine"] <= 8000
    assert row["use_for_training"] == False


def test_outlier_columns_exist(cleaned):
    assert "price_outlier" in cleaned.df.columns
    assert "engine_outlier" in cleaned.df.columns


def test_car_cleaner_gets_tools_from_cleaner():
    assert issubclass(CarCleaner, Cleaner)       # inheritance


def test_encoder_gives_same_word_same_number(cleaned):
    encoder = Encoder()
    encoder.fit(cleaned.df, ["make"])
    result = encoder.transform(cleaned.df)
    toyota_codes = result[cleaned.df["make"] == "Toyota"]["make"].unique()
    assert len(toyota_codes) == 1


def test_encoder_gives_minus_one_to_unseen_word(cleaned):
    encoder = Encoder()
    encoder.fit(cleaned.df, ["make"])
    new_car = cleaned.df.head(1).copy()
    new_car["make"] = "Ferrari"                 # never seen in training
    assert encoder.transform(new_car)["make"].iloc[0] == -1


def test_scaler_learns_from_training_rows_only(cleaned):
    train = cleaned.df.head(3)
    test = cleaned.df.tail(2)
    scaler = Scaler()
    scaler.fit(train, ["year"])
    scaler.transform(test)
    assert scaler.average["year"] == train["year"].mean()   # not the test average
