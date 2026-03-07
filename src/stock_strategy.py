import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime


def fetch_stock_data(symbol, start_date, end_date):
    """Fetch historical stock data using Yahoo Finance."""
    data = yf.download(symbol, start=start_date, end=end_date)
    return data


def moving_average_crossover_strategy(data, short_window=50, long_window=200):
    """
    Apply a moving average crossover strategy to the given stock data.

    Generates buy (1) and sell (-1) signals based on when the short-term
    moving average crosses the long-term moving average.
    """
    data = data.copy()

    # Calculate moving averages
    data['Short_MA'] = data['Close'].rolling(window=short_window).mean()
    data['Long_MA'] = data['Close'].rolling(window=long_window).mean()

    # Generate buy/sell signals (only after both MAs are valid)
    data['Signal'] = 0
    data.loc[data.index[long_window:], 'Signal'] = np.where(
        data['Short_MA'].iloc[long_window:] > data['Long_MA'].iloc[long_window:], 1, -1
    )

    return data


def backtest(data, initial_investment=10000):
    """
    Simulate portfolio performance based on trading signals.

    Uses the previous day's signal to determine the position for the current day,
    then calculates daily returns and cumulative portfolio value.
    """
    data = data.copy()

    data['Position'] = data['Signal'].shift(1)
    data['Daily_Return'] = data['Position'] * data['Close'].pct_change()
    data['Portfolio_Value'] = (1 + data['Daily_Return']).cumprod() * initial_investment

    return data


def plot_results(result, show=True):
    """Plot the portfolio value over time."""
    plt.figure(figsize=(10, 6))
    plt.plot(result['Portfolio_Value'], label="Portfolio Value")
    plt.title("Portfolio Value Over Time")
    plt.xlabel("Date")
    plt.ylabel("Value ($)")
    plt.legend()

    if show:
        plt.show()

    return plt


if __name__ == "__main__":
    symbol = "AAPL"
    start_date = "2020-01-01"
    end_date = datetime.now().strftime("%Y-%m-%d")

    data = fetch_stock_data(symbol, start_date, end_date)
    strategy_data = moving_average_crossover_strategy(data)
    result = backtest(strategy_data)

    print(result[['Close', 'Short_MA', 'Long_MA', 'Signal', 'Portfolio_Value']])

    plot_results(result)
