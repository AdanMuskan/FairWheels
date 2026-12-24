"""
service.py  -  Adan's glue between the screen and the backend.

It runs the same steps as pipeline.run_pipeline (load, clean, analyze,
train) but keeps the trained predictor, which the Price check tab needs.
Wafa's pipeline.py and model.py are not changed.
"""
import logging

from core.analysis import Analyzer
from core.cleaning import CarCleaner, Scaler
from core.loader import load_csv, setup_logging
from core.predictor import FairPricePredictor
from core import views


def prepare(file):
    """Returns everything app.py shows, as one dictionary."""
    setup_logging()
    df = load_csv(file)                            # Sabra: validation
    cleaned = CarCleaner().clean_all(df)           # Sabra: cleaning
    data = cleaned.df
    analyzer = Analyzer(data)                      # Wafa: analysis
    predictor = FairPricePredictor()
    evaluation = predictor.train(data)             # Wafa's train() inside

    # Sabra's Scaler, fitted on the training rows only: it makes "closest
    # listing" fair, because year, mileage and engine have different units
    used = data[data["use_for_training"].astype(str).str.lower() == "true"]
    scaler = Scaler()
    scaler.fit(used, ["year", "mileage", "engine"])
    logging.info("Service finished: %d rows", len(data))
    return {
        "cleaned_data": data,
        "cleaning_report": cleaned.summary(),
        "statistics": analyzer.descriptive_statistics(),
        "correlation": analyzer.correlation_matrix(),
        "model_evaluation": evaluation,
        "model": predictor,
        "raw_rows": len(df),
        "scaler": scaler,
        "demo": views.demo_car(data, predictor),     # the sample on the Overview tab
    }
