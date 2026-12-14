import pandas as pd
import pytest
from core.model import PriceModel


def test_model_requires_training_column():
    model = PriceModel()
    data = pd.DataFrame({
        'price': [100000, 200000]
    })

    with pytest.raises(ValueError):
        model.train(data)


def test_model_trains_successfully():
    model = PriceModel()

    data = pd.DataFrame({
        'make': ['Toyota', 'Honda'] * 30,
        'model': ['Corolla', 'Civic'] * 30,
        'year': [2020, 2021] * 30,
        'engine': [1300, 1500] * 30,
        'transmission': ['Manual', 'Automatic'] * 30,
        'mileage': list(range(10000,70000,1000)),
        'price': list(range(2000000,2600000,10000)),
        'use_for_training': [True] * 60
    })

    result = model.train(data)

    assert 'MAE' in result
    assert 'R2' in result
    assert result['Training rows'] > 0

