import pandas as pd
from core.analysis import Analyzer


def test_descriptive_statistics():
    data = pd.DataFrame({
        'addref': range(1, 11),
        'year': range(2010, 2020),
        'price': [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        'make': ['Toyota'] * 10
    })

    analyzer = Analyzer(data)
    result = analyzer.descriptive_statistics()

    assert 'price' in result.columns
    assert 'year' in result.columns
    assert 'addref' not in result.columns


def test_correlation_matrix():
    data = pd.DataFrame({
        'addref': range(1, 11),
        'year': range(2010, 2020),
        'price': range(100, 110)
    })

    analyzer = Analyzer(data)
    result = analyzer.correlation_matrix()

    assert 'addref' not in result.columns
    assert result.loc['year', 'price'] == 1.0


def test_detect_outliers():
    data = pd.DataFrame({
        'addref': range(1, 11),
        'price': [10, 11, 12, 13, 14, 15, 16, 17, 18, 1000]
    })

    analyzer = Analyzer(data)
    result = analyzer.detect_outliers()

    assert 'addref' not in result.columns
    assert result['price'].iloc[-1]


def test_original_data_unchanged():
    data = pd.DataFrame({
        'addref': range(1, 11),
        'price': range(100, 110)
    })

    original = data.copy()
    analyzer = Analyzer(data)

    analyzer.descriptive_statistics()
    analyzer.correlation_matrix()
    analyzer.detect_outliers()

    pd.testing.assert_frame_equal(data, original)