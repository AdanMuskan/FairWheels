import logging

from core.loader import load_csv, setup_logging
from core.cleaning import CarCleaner
from core.analysis import Analyzer
from core.model import PriceModel


def run_pipeline(file_path, output_path="cleaned_cars.csv"):
    """load -> clean -> analyze -> transform and train -> save."""
    setup_logging()
    df = load_csv(file_path)
    cleaned_data = CarCleaner().clean_all(df)
    data = cleaned_data.df
    analyzer = Analyzer(data)
    price_model = PriceModel()
    model_evaluation = price_model.train(data)   # encoding and scaling happen here
    data.to_csv(output_path, index=False)
    logging.info("Pipeline completed successfully.")
    return {
        "cleaned_data": data,
        "cleaning_report": cleaned_data.summary(),
        "statistics": analyzer.descriptive_statistics(),
        "correlation": analyzer.correlation_matrix(),
        "outliers": analyzer.detect_outliers(),
        "model_evaluation": model_evaluation,
        "model": price_model,        # NEW: the checker needs it for predict()
        "raw_rows": len(df),         # NEW: rows before cleaning
    }
