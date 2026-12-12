"""
cleaning.py  -  the "cleaner" of our project.

It has 5 small classes:
    Dataset     keeps the table + a diary of what we changed
    Cleaner     general cleaning tools (work on any table)
    CarCleaner  car-only tools. It INHERITS from Cleaner (gets all its tools)
    Encoder     turns words into numbers (Toyota -> 5)
    Scaler      puts numbers on the same scale

Every cleaning method does ONE small job and counts what it changed.
"""
import logging

# ---- Settings (change them here, in one place) ----
FAKE_MILEAGE = 123456          # this number is a filler, not a real mileage
ENGINE_MIN, ENGINE_MAX = 600, 8000   # real car engines (in cc) are inside this range
NUMBER_COLUMNS = ["year", "engine", "mileage"]
WORD_COLUMNS = ["city", "assembly", "body", "make", "model",
                "transmission", "fuel", "color", "registered"]


# =====================================================================
class Dataset:
    """Holds our table (self.df) and a diary of changes (self.report)."""

    def __init__(self, df):
        self.df = df.copy()          # copy, so the original table stays safe
        self.start_rows = len(df)
        self.report = {}             # example: {"duplicates_removed": 388}

    def note(self, what, number):
        """Write one line in the diary (and in the log file)."""
        self.report[what] = number
        logging.info("%s: %s", what, number)

    def summary(self):
        """Return the diary as text (we use it in the download report)."""
        lines = ["Rows at start: " + str(self.start_rows),
                 "Rows at end:   " + str(len(self.df))]
        for what, number in self.report.items():
            lines.append("- " + what + ": " + str(number))
        return "\n".join(lines)


# =====================================================================
class Cleaner:
    """General cleaning tools. Each tool takes a Dataset and changes it."""

    def remove_duplicates(self, data, ignore_column="addref"):
        """Remove repeated rows. We ignore the ad number, because the same
        car posted twice has two different ad numbers."""
        before = len(data.df)
        columns_to_compare = [c for c in data.df.columns if c != ignore_column]
        data.df = data.df.drop_duplicates(subset=columns_to_compare)
        data.df = data.df.reset_index(drop=True)
        data.note("duplicates_removed", before - len(data.df))

    def fill_numbers_with_median(self, data, columns):
        """Fill empty number boxes with the median (the middle value)."""
        for column in columns:
            empty = data.df[column].isna().sum()
            data.df[column] = data.df[column].fillna(data.df[column].median())
            data.note(column + "_filled_with_median", int(empty))

    def fill_words_with_unknown(self, data, columns):
        """Fill empty word boxes with the word 'Unknown'."""
        for column in columns:
            empty = data.df[column].isna().sum()
            data.df[column] = data.df[column].fillna("Unknown")
            data.note(column + "_filled_with_Unknown", int(empty))

    def flag_outliers(self, data, column):
        """Mark very unusual values using the IQR rule. We only MARK them
        (new column True/False). We do not delete them."""
        q1 = data.df[column].quantile(0.25)    # 25% of values are below this
        q3 = data.df[column].quantile(0.75)    # 75% of values are below this
        iqr = q3 - q1                          # the "middle 50%" width
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        is_outlier = (data.df[column] < low) | (data.df[column] > high)
        data.df[column + "_outlier"] = is_outlier
        data.note(column + "_outliers_flagged", int(is_outlier.sum()))


# =====================================================================
class CarCleaner(Cleaner):
    """Car-only cleaning. It gets all tools of Cleaner automatically."""

    def fix_fake_mileage(self, data):
        """123456 is a filler. Change it to 'missing' (NaN)."""
        is_fake = data.df["mileage"] == FAKE_MILEAGE
        data.df["mileage"] = data.df["mileage"].mask(is_fake)  # mask = hide where True
        data.note("fake_mileage_made_missing", int(is_fake.sum()))

    def drop_rows_without_price(self, data):
        """Price is what we want to predict, so a car without price is useless."""
        before = len(data.df)
        data.df = data.df.dropna(subset=["price"]).reset_index(drop=True)
        data.note("rows_without_price_removed", before - len(data.df))

    def fix_impossible_engine(self, data):
        """An engine smaller than 600 cc or bigger than 8000 cc is a typing
        mistake. Remember these rows, then make the engine 'missing'."""
        too_small = data.df["engine"] < ENGINE_MIN
        too_big = data.df["engine"] > ENGINE_MAX
        is_bad = too_small | too_big
        data.df["engine_was_bad"] = is_bad          # remember (removed at the end)
        data.df["engine"] = data.df["engine"].mask(is_bad)
        data.note("impossible_engines_made_missing", int(is_bad.sum()))

    def fix_assembly(self, data):
        """On PakWheels only imported cars have an assembly value.
        An empty box means the car was made in Pakistan, so we write 'Local'."""
        empty = data.df["assembly"].isna().sum()
        data.df["assembly"] = data.df["assembly"].fillna("Local")
        data.note("assembly_filled_with_Local", int(empty))

    def mark_rows_for_training(self, data):
        """Add a True/False column 'use_for_training'.
        False = the model should NOT learn from this row, because the price
        is in the top 1% (too extreme) or the engine size was impossible."""
        price_limit = data.df["price"].quantile(0.99)
        price_ok = data.df["price"] <= price_limit
        engine_ok = ~data.df["engine_was_bad"]       # ~ means "not"
        data.df["use_for_training"] = price_ok & engine_ok
        data.note("price_limit_99th_percentile", float(price_limit))
        data.note("rows_not_used_for_training", int((~data.df["use_for_training"]).sum()))

    def make_whole_numbers(self, data):
        """Year, engine, mileage and price should be whole numbers (2013, not 2013.0)."""
        for column in ["year", "engine", "mileage", "price"]:
            data.df[column] = data.df[column].round().astype(int)

    def clean_all(self, df):
        """Run every step in the right order. Returns a Dataset."""
        data = Dataset(df)
        data.df.columns = [c.strip().lower() for c in data.df.columns]

        self.remove_duplicates(data)                         # 1
        self.fix_fake_mileage(data)                          # 2
        self.drop_rows_without_price(data)                   # 3
        self.fix_impossible_engine(data)                     # 4
        self.fix_assembly(data)                              # 5
        self.fill_numbers_with_median(data, NUMBER_COLUMNS)  # 6
        other_words = [c for c in WORD_COLUMNS if c != "assembly"]
        self.fill_words_with_unknown(data, other_words)      # 7
        self.make_whole_numbers(data)                        # 8
        self.flag_outliers(data, "price")                    # 9
        self.flag_outliers(data, "engine")
        self.mark_rows_for_training(data)                    # 10

        data.df = data.df.drop(columns=["engine_was_bad"])   # helper column, not needed now
        return data


# =====================================================================
# Encoding and scaling.
# IMPORTANT: call fit() with the TRAINING rows only. Then use transform()
# on both train and test rows. This avoids "data leakage".
# =====================================================================
class Encoder:
    """Turns words into numbers. Example: Honda -> 0, Suzuki -> 1, Toyota -> 2."""

    def fit(self, df, columns):
        self.columns = columns
        self.codes = {}                      # example: {"make": {"Honda": 0, ...}}
        for column in columns:
            words = sorted(df[column].unique())
            self.codes[column] = {}
            for number, word in enumerate(words):
                self.codes[column][word] = number

    def transform(self, df):
        result = df.copy()
        for column in self.columns:
            # a word never seen in training gets the code -1
            result[column] = df[column].map(self.codes[column]).fillna(-1).astype(int)
        return result


class Scaler:
    """Puts numbers on the same scale: (value - average) / spread."""

    def fit(self, df, columns):
        self.columns = columns
        self.average = {}
        self.spread = {}
        for column in columns:
            self.average[column] = df[column].mean()
            self.spread[column] = df[column].std()

    def transform(self, df):
        result = df.copy()
        for column in self.columns:
            result[column] = (df[column] - self.average[column]) / self.spread[column]
        return result
