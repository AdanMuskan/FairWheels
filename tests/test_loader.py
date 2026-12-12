"""Tests for loader.py. Each test makes a small fake file and checks the result."""
import pytest
from core.loader import load_csv, DataLoadError, REQUIRED_COLUMNS

HEADER = ",".join(REQUIRED_COLUMNS)
ONE_CAR = "1,Lahore,,Sedan,Toyota,Corolla,2013,1300,Manual,Petrol,Silver,Lahore,145000,2870000"


def test_rejects_non_csv_file(tmp_path):
    file = tmp_path / "cars.txt"
    file.write_text(HEADER + "\n" + ONE_CAR)
    with pytest.raises(DataLoadError):
        load_csv(file)


def test_rejects_empty_file(tmp_path):
    file = tmp_path / "empty.csv"
    file.write_text("")
    with pytest.raises(DataLoadError):
        load_csv(file)


def test_rejects_header_only_file(tmp_path):
    file = tmp_path / "header_only.csv"
    file.write_text(HEADER + "\n")
    with pytest.raises(DataLoadError):
        load_csv(file)


def test_rejects_missing_columns(tmp_path):
    file = tmp_path / "bad.csv"
    file.write_text("make,model\nToyota,Corolla\n")
    with pytest.raises(DataLoadError) as error:
        load_csv(file)
    assert "price" in str(error.value)      # the message names the missing column


def test_rejects_file_that_does_not_exist(tmp_path):
    with pytest.raises(DataLoadError):
        load_csv(tmp_path / "nothing_here.csv")


def test_good_file_loads(tmp_path):
    file = tmp_path / "good.csv"
    file.write_text(HEADER + "\n" + ONE_CAR + "\n")
    table = load_csv(file)
    assert table.shape == (1, 14)
