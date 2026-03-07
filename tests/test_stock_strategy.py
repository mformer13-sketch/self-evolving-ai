import pandas as pd
import numpy as np
import pytest
from unittest.mock import patch

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from stock_strategy import (
    fetch_stock_data,
    moving_average_crossover_strategy,
    backtest,
)


def make_sample_data(n=300):
    """Create a simple synthetic OHLCV DataFrame for testing."""
    dates = pd.date_range(start="2020-01-01", periods=n, freq="B")
    rng = np.random.default_rng(42)
    close = np.linspace(100, 200, n) + rng.normal(0, 2, n)
    df = pd.DataFrame({
        "Open": close * 0.99,
        "High": close * 1.01,
        "Low": close * 0.98,
        "Close": close,
        "Volume": np.ones(n) * 1_000_000,
    }, index=dates)
    return df


class TestMovingAverageCrossoverStrategy:
    def test_returns_dataframe_with_expected_columns(self):
        data = make_sample_data()
        result = moving_average_crossover_strategy(data)
        assert "Short_MA" in result.columns
        assert "Long_MA" in result.columns
        assert "Signal" in result.columns

    def test_signal_values_are_one_or_minus_one(self):
        data = make_sample_data()
        result = moving_average_crossover_strategy(data)
        # Signals after long_window should be 1 or -1; before that they are 0
        signals_after = result['Signal'].iloc[200:]
        assert set(signals_after.unique()).issubset({1, -1})

    def test_does_not_mutate_input(self):
        data = make_sample_data()
        original_columns = list(data.columns)
        moving_average_crossover_strategy(data)
        assert list(data.columns) == original_columns

    def test_short_ma_window_respected(self):
        data = make_sample_data(n=300)
        result = moving_average_crossover_strategy(data, short_window=10, long_window=50)
        # Short_MA should be NaN for the first (short_window - 1) rows
        assert result['Short_MA'].iloc[:9].isna().all()
        assert not pd.isna(result['Short_MA'].iloc[9])

    def test_long_ma_window_respected(self):
        data = make_sample_data(n=300)
        result = moving_average_crossover_strategy(data, short_window=10, long_window=50)
        assert result['Long_MA'].iloc[:49].isna().all()
        assert not pd.isna(result['Long_MA'].iloc[49])


class TestBacktest:
    def test_returns_dataframe_with_expected_columns(self):
        data = make_sample_data()
        strategy_data = moving_average_crossover_strategy(data)
        result = backtest(strategy_data)
        assert "Position" in result.columns
        assert "Daily_Return" in result.columns
        assert "Portfolio_Value" in result.columns

    def test_portfolio_value_starts_near_initial_investment(self):
        data = make_sample_data()
        strategy_data = moving_average_crossover_strategy(data)
        result = backtest(strategy_data, initial_investment=10000)
        # The first non-NaN portfolio value should be close to 10000
        first_valid = result['Portfolio_Value'].dropna().iloc[0]
        assert abs(first_valid - 10000) < 100

    def test_does_not_mutate_input(self):
        data = make_sample_data()
        strategy_data = moving_average_crossover_strategy(data)
        original_columns = list(strategy_data.columns)
        backtest(strategy_data)
        assert list(strategy_data.columns) == original_columns

    def test_custom_initial_investment(self):
        data = make_sample_data()
        strategy_data = moving_average_crossover_strategy(data)
        result = backtest(strategy_data, initial_investment=50000)
        first_valid = result['Portfolio_Value'].dropna().iloc[0]
        assert abs(first_valid - 50000) < 500


class TestFetchStockData:
    @patch("stock_strategy.yf.download")
    def test_calls_yfinance_with_correct_args(self, mock_download):
        mock_download.return_value = make_sample_data()
        fetch_stock_data("AAPL", "2020-01-01", "2021-01-01")
        mock_download.assert_called_once_with("AAPL", start="2020-01-01", end="2021-01-01")

    @patch("stock_strategy.yf.download")
    def test_returns_dataframe(self, mock_download):
        sample = make_sample_data()
        mock_download.return_value = sample
        result = fetch_stock_data("AAPL", "2020-01-01", "2021-01-01")
        assert isinstance(result, pd.DataFrame)
