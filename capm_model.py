import pandas as pd
import numpy as np
import yfinance as yf
import statsmodels.api as sm
import matplotlib.pyplot as plt


#télécharger les données pour le taux sans risque
risk_free = yf.download('^TNX', start='2019-01-01', end='2023-12-31', interval='1mo')['Close'] / 100
#  Apple, Tesla, et S&P 500 index depuisYahoo Finance ( sur 5 ans)
apple = yf.download('AAPL', start='2019-01-01', end='2023-12-31', interval='1mo')
tesla = yf.download('TSLA', start='2019-01-01', end='2023-12-31', interval='1mo')
sp500 = yf.download('^GSPC', start='2019-01-01', end='2023-12-31', interval='1mo')

# combiner adjusted closing prices -> un seul DataFrame
data = pd.concat([apple['Close'], tesla['Close'], sp500['Close'], risk_free], axis=1)
data.columns = ['Apple', 'Tesla', 'SP500', 'Risk_Free']

# monthly returns
returns = data.pct_change().dropna()


#  excess returns
returns['Apple_Excess'] = returns['Apple'] - returns['Risk_Free']
returns['Tesla_Excess'] = returns['Tesla'] - returns['Risk_Free']
returns['SP500_Excess'] = returns['SP500'] - returns['Risk_Free']

mean_ap = np.mean(returns['Apple_Excess'])*100
vol_ap = np.std(returns['Apple_Excess'])*100

print('Mean simple return (monthly) of Apple ', mean_ap,'%')
print('Std. dev. simple return (monthly) of Apple ',vol_ap,'%')

# Fit linear regression model for Apple
X = returns['SP500_Excess']
X = sm.add_constant(X)
y = returns['Apple_Excess']
model_aapl = sm.OLS(y, X).fit()
#print un format présentable
print("Regression Summary for Apple:")
print(model_aapl.summary())


# Plot scatter plot with regression line for Apple
plt.figure(figsize=(10,6))
plt.scatter(returns['SP500_Excess'],returns['Apple_Excess'], label='Apple')
plt.plot(returns['SP500_Excess'], model_aapl.predict(X), color='red', label='Regression Line')
plt.xlabel('Excess Market Returns')
plt.ylabel('Excess Apple Returns')
plt.title('CAPM Model Regression: Apple')
plt.legend()
plt.grid(True)
plt.show()