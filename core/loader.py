"""
loader.py  -  the "security guard" of our project.

Job: open a CSV file and make sure it is OK before we use it.
It checks 4 things:
    1. Is it a .csv file?
    2. Can we open it?
    3. Is it empty?
    4. Does it have all the columns we need?
If something is wrong, it stops and says clearly what is wrong.
"""
import logging
import pandas as pd

# The 14 columns that our dataset must have.
REQUIRED_COLUMNS = [
    "addref", "city", "assembly", "body", "make", "model", "year",
    "engine", "transmission", "fuel", "color", "registered",
    "mileage", "price",
]


class DataLoadError(Exception):
    """Our own error. We raise it when the file is not good."""


def setup_logging(log_file="app.log"):
    """Start writing log messages into a file (call this once at the start)."""
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")


def fail(message):
    """Write the problem in the log file, then stop with our own error."""
    logging.error(message)
    raise DataLoadError(message)


def load_csv(file, required_columns=REQUIRED_COLUMNS):
    """Load a CSV file and check it.

    'file' can be a path like "data/cars.csv" or an uploaded file from Streamlit.
    Returns a pandas DataFrame (a table).
    """
    # Get the file name. (A text path has no .name, so we use the text itself.)
    file_name = str(getattr(file, "name", file))

    # Check 1: file type
    if not file_name.lower().endswith(".csv"):
        fail("Wrong file type: " + file_name + ". Please upload a .csv file.")

    # Check 2: can we open it?
    try:
        table = pd.read_csv(file)
    except FileNotFoundError:
        fail("File not found: " + file_name)
    except pd.errors.EmptyDataError:
        fail("The file is empty: " + file_name)

    # Check 3: a file with a header but no rows
    if len(table) == 0:
        fail("The file has no data rows: " + file_name)

    # Check 4: are all needed columns present?
    missing = []
    for column in required_columns:
        if column not in table.columns:
            missing.append(column)
    if len(missing) > 0:
        fail("Missing columns: " + ", ".join(missing))

    logging.info("Loaded %s: %d rows, %d columns", file_name,
                 table.shape[0], table.shape[1])
    return table
