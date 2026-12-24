"""
predictor.py  -  Adan's price predictor for the Price Check tab.

It EXTENDS Wafa's PriceModel (inheritance). Her file is not changed:
her train() still does the split, fit and metrics. This class only adds
what the screen needs: predict(), predict_range() and importances().
"""
import numpy as np
import pandas as pd

from core.model import PriceModel

NUMBERS = ["year", "engine", "mileage"]
WORDS = ["city", "assembly", "body", "make", "model", "transmission",
         "fuel", "color", "registered"]


class FairPricePredictor(PriceModel):

    def train(self, data):
        scores = super().train(data)             # Wafa's code does the real work
        self.names = list(self.model.feature_names_in_)   # columns the forest saw
        self.bases = []                          # the original car details
        for name in self.names:
            base = self._base_of(name)
            if base not in self.bases:
                self.bases.append(base)

        # details the form does not ask for get the most common value
        used = data[data["use_for_training"].astype(str).str.lower() == "true"]
        self.defaults = {}
        for base in self.bases:
            if base in NUMBERS:
                self.defaults[base] = float(used[base].median())
            else:
                self.defaults[base] = used[base].mode()[0]
        return scores

    @staticmethod
    def _base_of(name):
        """'make_Toyota' -> 'make'.  'year' -> 'year'."""
        if name in NUMBERS:
            return name
        for word in WORDS:
            if name.startswith(word + "_"):
                return word
        return name

    def _row(self, car):
        """One car -> one row in the same columns the forest was trained on."""
        values = dict(self.defaults)
        values.update(car)
        row = pd.Series(0.0, index=self.names)
        for base in self.bases:
            if base in NUMBERS:
                row[base] = float(values[base])
            else:
                column = f"{base}_{values[base]}"    # the dummy column of this word
                if column in row.index:              # a word never seen stays all 0
                    row[column] = 1.0
        return row.to_frame().T

    def predict(self, car):
        """car is a dictionary of details. Returns the fair price in PKR."""
        log_price = self.model.predict(self._row(car))[0]
        return float(np.expm1(log_price))            # undo the log

    def predict_range(self, car, low=10, high=90):
        """The spread of the 100 trees: a likely price range (default 80%)."""
        row = self._row(car).to_numpy(dtype=np.float32)
        logs = [tree.predict(row)[0] for tree in self.model.estimators_]
        prices = np.expm1(np.array(logs))
        return float(np.percentile(prices, low)), float(np.percentile(prices, high))

    def importances(self):
        """Importance of each car detail (the dummy columns are added up)."""
        totals = {}
        for name, value in zip(self.names, self.model.feature_importances_):
            base = self._base_of(name)
            totals[base] = totals.get(base, 0.0) + value
        return totals
