import logging

from core.loader import load_csv, setup_logging
from core.cleaning import CarCleaner
from core.analysis import Analyzer
from core.model import PriceModel

def run_pipeline(file_path, output_path="cleaned_cars.csv"):
    setup_logging()
    df = load_csv(file_path)
    cleaner = CarCleaner()
    cleaned_data = cleaner.clean_all(df)
    data=cleaned_data.df
    analyzer = Analyzer(data)
    statistics = analyzer.descriptive_statistics()
    correlation = analyzer.correlation_matrix()
    outliers = analyzer.detect_outliers()
    price_model=PriceModel()
    model_evaluation=price_model.train(data)
    data.to_csv(output_path, index=False)
    logging.info("Pipeline completed successfully.")
    return {
        "cleaned_data": data,
        "cleaning_report": cleaned_data.summary(),
        "statistics": statistics,
        "correlation": correlation,
        "outliers": outliers,
        "model_evaluation": model_evaluation
    }