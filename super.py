#Importing libraries
# Basic handling
import pandas as pd
import numpy as np
from math import sqrt
from sklearn.metrics import mean_squared_error, mean_absolute_error, brier_score_loss
# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
# Time-series analysis
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
# Regime-switching
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
# GARCH
from arch import arch_model

# Load your dataset
data = pd.read_excel("C:/Coding/Python/Janhavi/project/dataset_inr_usd_volatility.xlsx", parse_dates=["Date"], index_col="Date")
# Preview
print(data.head())
print(data.info())

data = data.dropna(subset=['inr/usd', 'Brent crude', 'DXY index'])
# Calculate log returns
data['INR_Returns'] = np.log(data['inr/usd'] / data['inr/usd'].shift(1))
data['Brent_Returns'] = np.log(data['Brent crude'] / data['Brent crude'].shift(1))
data['DXY_Returns'] = np.log(data['DXY index'] / data['DXY index'].shift(1))
# Drop first row (NaNs from shift)
data = data.dropna(subset=['INR_Returns', 'Brent_Returns', 'DXY_Returns'])
# Save full dataset
data.to_excel("returns_dataset.xlsx", index=True)
print("Returns dataset saved as 'returns_dataset.xlsx'")

# ADF test
def adf_test(series, name):
    result = adfuller(series, autolag='AIC')
    print(f"ADF Test for {name}:")
    print(f"  Test Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}\n")
adf_test(data['INR_Returns'], 'INR/USD')
adf_test(data['Brent_Returns'], 'Brent crude')
adf_test(data['DXY_Returns'], 'DXY index')

#KPSS test
def kpss_test(series):
    statistic, p_value, _, _ = kpss(series, regression='c', nlags="auto")
    return {'KPSS Statistic': statistic, 'p-value': p_value}
print("KPSS INR/USD:", kpss_test(data['INR_Returns']))
print("KPSS Brent crude:", kpss_test(data['Brent_Returns']))
print("KPSS DXY index:", kpss_test(data['DXY_Returns']))

# Correlation heatmap
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.show()
# Granger causality test 
grangercausalitytests(data[['INR_Returns','Brent_Returns']], maxlag=5)

# Fit GARCH(1,1) model
garch_model = arch_model(data['INR_Returns']*1000, vol='GARCH', p=1 , q=1)
garch_fit = garch_model.fit(disp='off')
print(garch_fit.summary())
result = garch_model.fit()
result.summary()
print(data['INR_Returns'].describe())

from statsmodels.stats.diagnostic import acorr_ljungbox
ljung_box = acorr_ljungbox(garch_fit.resid, lags=[10], return_df=True)
print(ljung_box)
from statsmodels.stats.diagnostic import het_arch
print(het_arch(garch_fit.resid))
plt.plot(garch_fit.conditional_volatility)
plt.title("Estimated Conditional Volatility")
plt.show()
cond_vol = garch_fit.conditional_volatility
data['cond_vol'] = cond_vol

# Define 2-regime Markov model on GARCH volatility
mrs_model = sm.tsa.MarkovRegression(
    cond_vol,
    k_regimes=2,
    trend='c',
    switching_variance=True
)
mrs_res = mrs_model.fit(maxiter=500, method='nm', disp=True)
print(mrs_res.summary())

exog_vars = data[['Brent crude', 'DXY index']]
# Fit regime switching model with exogenous regressors
mod = sm.tsa.MarkovRegression(
    cond_vol, k_regimes=2, trend='c', exog=exog_vars, switching_variance=True
)
res = mod.fit()
print(res.summary())

#align cond_vol
# If cond_vol is a Series from garch_fit, attach it to data; otherwise use existing column.
if 'cond_vol' not in data.columns:
    cond_vol = pd.Series(garch_fit.conditional_volatility, index=data.index[-len(garch_fit.conditional_volatility):])
    data = data.loc[cond_vol.index]
    data['cond_vol'] = cond_vol.values
else:
    # ensure cond_vol variable is the same series used below
    cond_vol = pd.Series(data['cond_vol'], index=data.index)

print("data rows:", len(data), "cond_vol rows:", len(cond_vol))
print(cond_vol.head())
print(mrs_res.mle_retvals)   # check convergence status

# Get smoothed probabilities
smoothed_probs = mrs_res.smoothed_marginal_probabilities
print(smoothed_probs.shape)  
print(smoothed_probs.head())
#most likely regime sequence
most_likely = smoothed_probs.idxmax(axis=1)
print(most_likely.value_counts())
#merging with volatility series
regime_data = pd.concat([data['cond_vol'], most_likely], axis=1)
regime_data.columns = ['cond_vol', 'Regime']
print(regime_data.head())
#plot regimes on volatility
plt.figure(figsize=(12,6))
plt.plot(data.index, data['cond_vol'], label="Conditional Volatility")
plt.fill_between(
    data.index, 0, data['cond_vol'],
    where=most_likely==1,
    color="red", alpha=0.3, label="High Volatility Regime"
)
plt.fill_between(
    data.index, 0, data['cond_vol'],
    where=most_likely==0,
    color="green", alpha=0.3, label="Low Volatility Regime"
)
plt.legend()
plt.show()

#extracting contiguous high-volatility episodes
episodes = []
curr_start = None
prev_date = None
for date, val in most_likely.items():
    if val == 1 and curr_start is None:
        curr_start = date
    if val == 0 and curr_start is not None:
        episodes.append((curr_start, prev_date))
        curr_start = None
    prev_date = date
# close last episode
if curr_start is not None:
    episodes.append((curr_start, prev_date))
print("High-volatility episodes (start - end - days):")
for s,e in episodes:
    print(s.date(), "-", e.date(), "-", (e - s).days + 1)
# Summary stats
pct_time_high = most_likely.mean() * 100
n_switches = int(most_likely.diff().abs().sum())
mean_episode_len = np.mean([(e[1]-e[0]).days+1 for e in episodes]) if episodes else 0
print(f"Percent time in high volatility: {pct_time_high:.2f}%")
print(f"Number of regime switches: {n_switches}")
print(f"Mean high-vol episode length (days): {mean_episode_len:.1f}")

#spliting data for forecasting
split = int(len(cond_vol) * 0.8)
train_idx = cond_vol.index[:split]
test_idx  = cond_vol.index[split:]
train = data.loc[train_idx].copy()
test  = data.loc[test_idx].copy()
print("Train period:", train_idx[0].date(), "to", train_idx[-1].date())
print("Test  period:", test_idx[0].date(), "to", test_idx[-1].date())
# Step 6: rolling GARCH one-step forecasts
history = (train['INR_Returns'] * 1000).copy()
garch_rolling_preds = []

for t in range(len(test)):
    am = arch_model(history, vol='GARCH', p=1, q=1)
    fit = am.fit(disp='off', show_warning=False)
    fc = fit.forecast(horizon=1)
    var_fc = fc.variance.values[-1, -1]  # one-step variance forecast (in scaled units)
    vol_fc = np.sqrt(var_fc) / 1000.0    # scale back to original units (divide by 1000)
    garch_rolling_preds.append(vol_fc)
    # add the actual next return (scaled) into history for next iteration
    history = pd.concat([history, pd.Series([test['INR_Returns'].iloc[t]*1000], index=[test.index[t]])])

garch_preds = pd.Series(garch_rolling_preds, index=test_idx)
print("GARCH predictions (first 5):")
print(garch_preds.head())

# Build and fit Markov Switching model on full data
final_model = sm.tsa.MarkovRegression(
    endog=data['cond_vol'],  # dependent variable
    k_regimes=2,
    exog=data[['Brent crude', 'DXY index']],
    switching_variance=True
)
final_result = final_model.fit()
# In-sample predictions
pred = final_result.predict()
# Combining data
output = data.copy()
output['Predicted_vol'] = pred
output['Regime_0_prob'] = final_result.smoothed_marginal_probabilities[0]
output['Regime_1_prob'] = final_result.smoothed_marginal_probabilities[1]
# Save to CSV
output.to_csv('Markov_regime_output.csv')
print("Saved output to Markov_regime_output.csv")
# Get regime 1 probabilities
regime_probs = final_result.smoothed_marginal_probabilities[1] 
#  Visualize regime behavior
import matplotlib.pyplot as plt
plt.figure(figsize=(12,6))
plt.plot(data.index, data['cond_vol'], label='Observed Volatility')
plt.plot(data.index, pred, label='Predicted Volatility', color='orange')
plt.title('INR/USD Conditional Volatility - Regime Switching Model')
plt.legend()
plt.show()
plt.figure(figsize=(12,4))
plt.plot(data.index, regime_probs, label='Regime 1 Probability', color='red')
plt.title('Smoothed Probability of High Volatility Regime')
plt.legend()
plt.show()

# Naive forecast for high-vol regime probability
high_vol_prob_forecast = pd.Series(
    final_result.smoothed_marginal_probabilities.iloc[-1, 1],
    index=test.index
)
# Predicted volatility (in-sample)
pred_vol = final_result.predict()
output_test = test.copy()
output_test['Predicted_vol_MRS'] = pred_vol.iloc[-len(test):] 
output_test['High_vol_prob'] = high_vol_prob_forecast
output_test.to_csv('MRS_forecast_output.csv')

#test_idx is your test period index
test_idx = test.index

#Realized volatility (absolute returns)
realized_vol = np.abs(test['INR_Returns'])
realized_vol = realized_vol.reindex(test_idx)

# GARCH rolling predictions (already scaled to original returns)
garch_preds = pd.Series(garch_rolling_preds, index=test_idx)

#MRS predicted volatility
# Scale to match realized returns
mrs_preds = pd.Series(final_result.predict().iloc[-len(test):], index=test_idx)

# If you multiplied returns by 1000 for GARCH, scale MRS accordingly
mrs_preds_scaled = mrs_preds / 1000.0 

# Evaluation
def print_eval(actual, forecast, name):
    rmse = sqrt(mean_squared_error(actual, forecast))
    mae  = mean_absolute_error(actual, forecast)
    print(f"{name} -> RMSE: {rmse:.6f}, MAE: {mae:.6f}")
print_eval(realized_vol, garch_preds, "GARCH rolling")
print_eval(realized_vol, mrs_preds_scaled, "MRS predicted vol")

#High-vol regime probability (naive forecast)
# Use last in-sample smoothed probability as a constant forecast
mrs_prob_forecasts = pd.Series(final_result.smoothed_marginal_probabilities.iloc[-1, 1],
                               index=test_idx)
# Brier score: top 10% realized volatility = high-vol regime
threshold = realized_vol.quantile(0.90)
true_high = (realized_vol > threshold).astype(int)
brier = brier_score_loss(true_high.fillna(0), mrs_prob_forecasts.fillna(0))
print(f"Brier score (MRS prob forecasts): {brier:.6f}   (lower is better)")

#Finding best(optimized GARCH model)
garch11 = arch_model(data['INR_Returns']*1000, vol='GARCH', p=1, q=1).fit(disp='off')
garch12 = arch_model(data['INR_Returns']*1000, vol='GARCH', p=1, q=2).fit(disp='off')
if garch11.aic < garch12.aic:
    best_garch = garch11
    order = (1,1)
else:
    best_garch = garch12
    order = (1,2)
print("Optimized GARCH order:", order, "AIC:", best_garch.aic)

#finding best(optimized mrs model)
exog_vars = data[['Brent crude', 'DXY index']]
mrs2 = sm.tsa.MarkovRegression(data['cond_vol'], k_regimes=2, exog=exog_vars, switching_variance=True).fit()
mrs3 = sm.tsa.MarkovRegression(data['cond_vol'], k_regimes=3, exog=exog_vars, switching_variance=True).fit()
if mrs2.aic < mrs3.aic:
    best_mrs = mrs2
    regimes = 2
else:
    best_mrs = mrs3
    regimes = 3
print("Optimized MRS regimes:", regimes, "AIC:", best_mrs.aic)

#Visualization
#MRS Model actual vs predicted volatility
plt.figure(figsize=(10,5))
plt.plot(test.index, test['INR_Returns'].abs(), label='Actual Volatility')
plt.plot(test.index, mrs_preds_scaled, label='Predicted (MRS)')
plt.title("Actual vs Predicted Volatility (MRS Model)")
plt.legend()
plt.show()
#Regime identification
plt.figure(figsize=(12,6))
plt.plot(data.index, data['cond_vol'], label='Observed Volatility', color='black', lw=1.5)
plt.fill_between(data.index, 0, data['cond_vol'],
                 where=final_result.smoothed_marginal_probabilities[1] > 0.5,
                 color='red', alpha=0.3, label='High Volatility Regime')
plt.title('High and Low Volatility Regimes (Markov Switching)')
plt.legend()
plt.grid(True)
plt.show()

#Evaluation plot
metrics = {'GARCH': 0.002077, 'MRS': 0.002014}
plt.bar(metrics.keys(), metrics.values())
plt.title("RMSE Comparison of Models")
plt.ylabel("RMSE")
plt.show()
#histogram of returns
plt.hist(data['INR_Returns'], bins=50)
plt.title("Distribution of INR/USD Returns")
plt.show()
#actual volatility vs garch,mrs prediction plot
plt.figure(figsize=(10,5))
plt.plot(test.index, realized_vol, label='Actual', color='black', lw=1)
plt.plot(test.index, garch_preds, label='GARCH Forecast', color='blue')
plt.plot(test.index, mrs_preds_scaled, label='MRS Forecast', color='orange')
plt.title('Actual vs Predicted Volatility (GARCH vs MRS)')
plt.legend()
plt.show()

comparison = pd.DataFrame({
    'Model': ['GARCH', 'MRS'],
    'RMSE': [0.002077, 0.002014],
    'MAE':  [0.001729, 0.001667]
})
print(comparison)
comparison.to_csv('model_comparison.csv', index=False)


