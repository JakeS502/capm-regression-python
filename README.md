# CAPM Regression Model (Python)

This project estimates the beta of Apple and Tesla relative to the S&P 500 using the Capital Asset Pricing Model (CAPM).

It downloads financial data from Yahoo Finance, computes excess returns, and runs an OLS regression to estimate alpha and beta values.  
The code also produces a scatter plot with the regression line.

## Tools & Libraries
- Python
- pandas, numpy, yfinance
- statsmodels
- matplotlib

## Run it locally
```bash
python3 capm_model.py
