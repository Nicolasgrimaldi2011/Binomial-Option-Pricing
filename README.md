# How can you put a fair price on a bet about the future?

An explorable explanation of the **binomial option pricing model**, built with Streamlit and Plotly, using real Apple (AAPL) stock data.

The app explains, step by step, how to find the fair price of a call option without predicting the future: first with a one-step example, then with an interactive binomial tree, and finally by showing that the tree's price converges to the Black-Scholes formula as the number of steps grows. Two sliders let the reader change the number of steps and the volatility, and both graphs update live.

## How to run

1. Install Python 3.10 or later.
2. Open a terminal in the project folder and install the libraries:
   ```
   python -m pip install -r requirements.txt
   ```
3. Launch the app:
   ```
   python -m streamlit run app.py
   ```
4. The app opens in your browser at http://localhost:8501.

## Files

- `app.py`: the full app (data, model, visualizations, explanations)
- `requirements.txt`: the Python libraries needed
- `aapl_backup.csv`: a backup of the price data, used if Yahoo Finance is unavailable
- `.streamlit/config.toml`: the app’s color theme

## Data

- Apple (AAPL) daily closing prices over the last year, from [Yahoo Finance](https://finance.yahoo.com/quote/AAPL), downloaded with the [yfinance](https://github.com/ranaroussi/yfinance) library.
- Prices are adjusted for dividends and splits. The annual volatility is the standard deviation of daily log returns, multiplied by √252.
- The data is downloaded live (cached for one hour). If the download fails, the app uses `aapl_backup.csv`.

## Sources

- Cox, J., Ross, S. & Rubinstein, M. (1979). *Option Pricing: A Simplified Approach.* Journal of Financial Economics.
- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities.* Journal of Political Economy.
- Tools: Python, Streamlit, Plotly, NumPy, pandas, SciPy.