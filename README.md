# S&P 500 Stock Market Performance: Statistical & Time-Series Analysis (2014–2017)

## Project Overview
This project analyzes daily historical stock performance, return volatility, distribution shapes, non-parametric hypothesis tests, time-series dynamics, and correlation patterns across five S&P 500 stocks (**`AAPL`**, **`JNJ`**, **`JPM`**, **`MSFT`**, and **`PG`**) using `S&P 500 Stock Prices 2014-2017.csv` (`2014-01-02` to `2017-12-29`). The goal is to compare risk-return profiles, test relationships involving returns and trading volume, inspect rolling trends and volatility, and provide clear analytical conclusions.

## Key Findings
- **Risk–Return & Distribution Profile:** Descriptive metrics and distribution diagnostics (`SciPy`) compare closing price levels, daily percentage returns, dispersion (`std`, `IQR`), skewness, excess kurtosis, and non-normality across `AAPL`, `JNJ`, `JPM`, `MSFT`, and `PG`.
- **Non-Parametric Hypothesis Tests:** Wilcoxon signed-rank tests evaluate shifts from zero on daily returns, Spearman rank correlations test trading volume against signed returns and return magnitude (`|daily_return|`), and Kruskal-Wallis tests compare return distributions across the five stocks.
- **Time-Series & Correlation Structure:** `Statsmodels` diagnostics (`20-day` and `50-day` moving averages, `20-day` rolling volatility, `ACF`/`PACF`, and seasonal decomposition) capture shifting volatility regimes alongside cautious interpretation of decomposed seasonality, while Spearman correlation matrices examine co-movement across returns, volume/return magnitude, and rolling volatility.

## Visual Highlights
![Closing Prices and Daily Percentage Returns](figures/01_closing_prices_and_daily_returns.png)[cite: 4]
*Top: upward closing price trajectories across `AAPL`, `JNJ`, `JPM`, `MSFT`, and `PG` over `2014–2017`. Bottom: daily percentage returns fluctuating around `0%` with distinct volatility bursts and extreme spikes[cite: 4].*

![AAPL Moving Averages and 20-Day Rolling Volatility](figures/02_aapl_trends_and_rolling_volatility.png)[cite: 4]
*Top: `AAPL` closing price overlaid with 20-day and 50-day moving averages[cite: 4]. Bottom: 20-day rolling return volatility alternating between calmer intervals and sharper risk spikes[cite: 4].*

![AAPL ACF and PACF](figures/03_aapl_acf_pacf.png)[cite: 4]
*Autocorrelation (`ACF`) and partial autocorrelation (`PACF`) over 20 lags on `AAPL` daily returns, showing minimal linear autocorrelation at daily lags[cite: 4].*

![AAPL Seasonal Decomposition](figures/04_aapl_seasonal_decomposition.png)[cite: 4]
*Multiplicative time-series decomposition (`observed`, `trend`, `seasonal`, `resid`) on `AAPL`—interpreted carefully given financial market non-stationarity[cite: 4].*

![Spearman Correlation of Daily Returns](figures/05_spearman_return_correlation.png)[cite: 4]
*Spearman correlation matrix of daily percentage returns across `AAPL`, `JNJ`, `JPM`, `MSFT`, and `PG`, highlighting moderate positive co-movement across stocks[cite: 4].*

![Volume vs Signed Returns and Return Magnitude](figures/06_volume_vs_returns_and_magnitude.png)[cite: 4]
*Left: trading volume against signed daily returns centered near `0%`[cite: 4]. Right: trading volume against absolute return magnitude (`|daily_return|`), showing larger price swings tend to coincide with higher trading activity[cite: 4].*

![Spearman Correlation of 20-Day Rolling Volatility](figures/07_rolling_volatility_correlation.png)[cite: 4]
*Spearman correlation matrix of 20-day rolling volatility across the five selected stocks, reflecting shared market-wide risk regimes[cite: 4].*

## Libraries & Tools
- **Python 3.10+** & **Jupyter Notebook** (`Week6.ipynb`)
- **pandas & numpy** (data loading, cleaning, chronological sorting, return calculations, descriptive statistics)
- **scipy** (normality checks, Wilcoxon signed-rank, Spearman correlation, Kruskal-Wallis tests)
- **statsmodels** (moving averages, rolling volatility, `ACF`/`PACF`, `seasonal_decompose`)
- **matplotlib & plotly** (static time-series/exploratory plots and interactive correlation charts)

## Installation Requirements
1. Open the project folder (`Week6_DataScience_Project`) and make sure `S&P 500 Stock Prices 2014-2017.csv` is present in the root directory[cite: 4].
2. Install the required libraries:
   ```bash
   pip install pandas numpy scipy statsmodels matplotlib plotly jupyter
