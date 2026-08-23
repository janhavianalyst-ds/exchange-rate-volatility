# Exchange Rate Volatility Forecasting

## 📌 Project Overview

This project analyzes and forecasts **INR/USD exchange rate volatility** using statistical time-series models. The analysis focuses on identifying different volatility regimes and evaluating whether a **Markov Regime-Switching (MRS) model** can improve forecasting performance compared with a baseline **GARCH(1,1)** model.

The project also incorporates global economic indicators to investigate their role in explaining exchange-rate volatility.

## 🎯 Objectives

* Analyze the time-varying volatility of the INR/USD exchange rate.
* Model volatility using **GARCH(1,1)**.
* Identify high- and low-volatility regimes using a **Markov Regime-Switching model**.
* Incorporate **Brent Crude Oil** and **DXY Index** as exogenous variables.
* Compare forecasting performance using **RMSE and MAE**.
* Evaluate the ability of the models to capture changing volatility conditions.

## 🛠️ Tools & Technologies

* **Python**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Statistical Time-Series Analysis**
* **GARCH(1,1)**
* **Markov Regime-Switching**
* **Data Visualization**

## 📊 Methodology

### 1. Data Preparation

* Prepared daily INR/USD exchange-rate data.
* Calculated exchange-rate returns for volatility analysis.
* Integrated relevant global economic indicators.

### 2. Exploratory Analysis

* Examined the distribution and behaviour of INR/USD returns.
* Visualized conditional volatility and volatility clustering.
* Analyzed relationships between the exchange rate and external drivers.

### 3. GARCH Modeling

A **GARCH(1,1)** model was used as the baseline volatility model to capture time-varying conditional variance and volatility clustering.

### 4. Markov Regime-Switching Model

A **Markov Regime-Switching model** was implemented to identify distinct volatility states, allowing the model to capture transitions between **low- and high-volatility regimes**.

The model was also extended using exogenous variables to investigate the influence of global economic factors.

### 5. Model Evaluation

The models were evaluated using:

* **Root Mean Squared Error (RMSE)**
* **Mean Absolute Error (MAE)**

An **80:20 train-test split** was used for forecasting evaluation.

## 📈 Key Results

* Analyzed **913 daily INR/USD observations**.
* Identified distinct **high- and low-volatility regimes** in the exchange-rate series.
* The low-volatility regime showed approximately **99.4% persistence**.
* The Markov Regime-Switching model achieved:

  * **3.03% lower RMSE**
  * **3.58% lower MAE**

  compared with the baseline GARCH model.

These results indicate that explicitly modelling changes in volatility regimes can improve INR/USD volatility forecasting compared with a single-regime GARCH approach.

## 📁 Repository Contents

| File                               | Description                                                  |
| ---------------------------------- | ------------------------------------------------------------ |
| `super.py`                         | Python implementation of the analysis and forecasting models |
| `dataset_inr_usd_volatility.xlsx`  | INR/USD volatility dataset                                   |
| `returns_dataset.xlsx`             | Returns dataset used for modeling                            |
| `model_comparison.csv`             | Model performance comparison                                 |
| `MRS_forecast_output.csv`          | Markov Regime-Switching forecast results                     |
| `Markov_regime_output.csv`         | Estimated regime-related outputs                             |
| `actual_allpredictionsplot.png`    | Actual vs predicted values                                   |
| `evaluationplot.png`               | Model evaluation visualization                               |
| `high_low_volatility_regime.png`   | High- and low-volatility regime visualization                |
| `cond_vol_regimeplot.png`          | Conditional volatility across regimes                        |
| `estimated conditionalvola.png`    | Estimated conditional volatility                             |
| `mrs_model_act_vs_pred.png`        | MRS actual vs predicted values                               |
| `markov_exog_pred_vs_obser.png`    | Predicted vs observed values with exogenous variables        |
| `smoothed_prob_regime1.png`        | Smoothed regime probabilities                                |
| `inr_usd_returns_distribution.png` | INR/USD returns distribution                                 |
| `heatmap.png`                      | Correlation heatmap                                          |

## 🔍 Key Insights

The analysis demonstrates that INR/USD volatility is not constant over time and can transition between different volatility states. Modelling these regime changes provides additional information beyond a conventional single-regime volatility model.

The results highlight the usefulness of **regime-switching models for financial time-series forecasting**, particularly when market volatility changes across different periods.

