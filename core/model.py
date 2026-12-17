import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from core.cleaning import Encoder, Scaler

# the car details that the checker form asks for
FEATURES = ["make", "model", "year", "engine", "mileage", "city", "transmission"]
NUMBERS = ["year", "engine", "mileage"]


class PriceModel:
    """Holds an encoder, a scaler and a forest (composition)."""

    def __init__(self):
        self.encoder = Encoder()
        self.scaler = Scaler()
        self.model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                           random_state=42, n_jobs=-1)
        self.features = None                  # filled by train()

    def _transform(self, table):
        """Words -> numbers, then scale. Uses what was learned in training."""
        words = table.copy()
        for column in self.encoder.columns:
            words[column] = words[column].astype(str)
        numbers = self.scaler.transform(self.encoder.transform(words))
        # a column with one single value has no spread, so replace inf / NaN by 0
        return numbers.replace([np.inf, -np.inf], 0).fillna(0)

    def train(self, data):
        if "use_for_training" not in data.columns:
            raise ValueError("use_for_training column is missing.")
        mask = data["use_for_training"].astype(str).str.lower() == "true"
        data = data[mask].copy()
        self.features = [c for c in FEATURES if c in data.columns]
        data = data.drop_duplicates(subset=self.features + ["price"])
        data["price"] = pd.to_numeric(data["price"], errors="coerce")
        data = data.dropna(subset=["price"])
        data = data[data["price"] > 0]
        if len(data) < 10:
            raise ValueError("Not enough valid rows for model training.")

        y = np.log1p(data["price"])
        X_train, X_test, y_train, y_test = train_test_split(
            data[self.features], y, test_size=0.2, random_state=42)

        # fit on TRAINING rows only, so nothing leaks from the test rows
        words = [c for c in self.features if c not in NUMBERS]
        self.encoder.fit(X_train.astype({c: str for c in words}), words)
        self.scaler.fit(X_train, [c for c in self.features if c in NUMBERS])
        self.model.fit(self._transform(X_train), y_train)

        predicted = np.expm1(self.model.predict(self._transform(X_test)))
        actual = np.expm1(y_test).to_numpy()
        baseline = np.full(len(actual), np.expm1(y_train.median()))

        # weak spots: rare makes and very expensive cars
        rare_mae = None
        if "make" in self.features:
            counts = X_train["make"].value_counts()
            rare = X_test["make"].map(counts).fillna(0).to_numpy() < 100
            if rare.any():
                rare_mae = mean_absolute_error(actual[rare], predicted[rare])
        costly = actual >= np.quantile(actual, 0.90)

        scores = {
            "MAE": mean_absolute_error(actual, predicted),
            "R2": r2_score(actual, predicted),
            "Baseline MAE": mean_absolute_error(actual, baseline),
            "Training rows": len(X_train),
            "Testing rows": len(X_test),
            "Typical error %": float(np.median(np.abs(predicted - actual) / actual) * 100),
            "Rare make MAE": rare_mae,
            "Expensive car MAE": mean_absolute_error(actual[costly], predicted[costly]),
        }
        logging.info("Model trained: MAE=%.0f R2=%.3f", scores["MAE"], scores["R2"])
        return scores

    def predict(self, car):
        """car is a dictionary of details. Returns the fair price in PKR."""
        if self.features is None:
            raise ValueError("Train the model before predicting.")
        row = pd.DataFrame([car])[self.features]
        log_price = self.model.predict(self._transform(row))[0]
        return float(np.expm1(log_price))       # undo the log
