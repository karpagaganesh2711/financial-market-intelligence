## 🚀 Live Demo

- **Live Dashboard:** https://financial-market-intelligence-flxbjj2smf8cttrfyeaivl.streamlit.app/
- **FastAPI Backend:** https://financial-market-intelligence-czy5.onrender.com/
- **API Documentation:** https://financial-market-intelligence-czy5.onrender.com/docs
- **GitHub Repository:** https://github.com/karpagaganesh2711/financial-market-intelligence

## 📸 Application Preview

The application provides:
- Latest stock closing price
- Predicted market regime
- Prediction probability distribution
- Historical stock price visualization
- Market volatility analysis
- Portfolio risk analytics

# Financial Market Intelligence & Risk Analytics

An end-to-end Data Science and Machine Learning project for identifying stock market regimes, analysing financial risk, and evaluating regime-based portfolio strategies.

The project uses historical Reliance Industries stock data (`RELIANCE.NS`) to investigate whether machine-learning-based market regime detection can support more risk-aware portfolio positioning.

## Project Overview

Financial markets move through different conditions, including bullish, bearish, and neutral trends, with varying volatility levels.

This project combines financial feature engineering, Random Forest classification, historical backtesting, and risk analytics to identify these market conditions.

**Primary objective:** Predict the next-day market regime using historical market information and evaluate a regime-based investment strategy.

## Key Results

### Machine Learning Model

| Metric | Result |
|---|---:|
| Accuracy | 72.88% |
| Balanced Accuracy | 70.25% |
| Macro F1-score | 0.7007 |
| Weighted F1-score | 0.7329 |
| Training samples | 2,142 |
| Testing samples | 719 |
| Features | 40 |
| Market regimes | 9 |

The model was evaluated using a chronological split:
- Training: 2015–2023
- Testing: 2024–2026

### Backtesting Results

| Metric | Buy & Hold | Regime Strategy |
|---|---:|---:|
| Total Return | 6.08% | 8.71% |
| Maximum Drawdown | -27.67% | -24.27% |
| Annualized Volatility | 22.70% | 12.76% |
| Sharpe Ratio | 0.20 | 0.29 |
| Market Exposure | 100% | 33.24% |

The initial backtest excludes transaction costs.

### Transaction Cost Sensitivity

| Transaction Cost | Strategy Return |
|---|---:|
| 0.05% | 5.91% |
| 0.10% | 3.19% |
| 0.20% | -2.06% |

The results show that transaction costs materially affect strategy performance.

## Market Regime Classification

The model identifies nine market conditions:

- Bullish / Low Risk
- Bullish / Normal
- Bullish / High Risk
- Bearish / Low Risk
- Bearish / Normal
- Bearish / High Risk
- Neutral / Low Risk
- Neutral / Normal
- Neutral / High Risk

Volatility thresholds are calculated using the training period and applied to subsequent observations.

## Technology Stack

**Programming:** Python

**Data Analysis:** Pandas, NumPy

**Machine Learning:** Scikit-learn, Random Forest

**Visualization:** Matplotlib, Seaborn, Plotly

**Backend:** FastAPI, Uvicorn

**Frontend:** Streamlit

**Testing:** Pytest

**Data Source:** Yahoo Finance via yfinance

## Project Architecture

```text
financial-market-intelligence/
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── market_regime_random_forest_final.pkl
│   └── market_regime_features_final.pkl
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_advanced_feature_engineering.ipynb
│   ├── 04_backtesting.ipynb
│   ├── 05_walk_forward_modeling.ipynb
│   ├── 06_strategy_backtesting.ipynb
│   └── 07_market_regime_analysis.ipynb
│
├── src/
│   ├── config.py
│   ├── data_cleaner.py
│   ├── data_loader.py
│   ├── main.py
│   └── regime_predictor.py
│
├── tests/
│   ├── conftest.py
│   └── test_regime_predictor.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd financial-market-intelligence
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

### 1. Start the FastAPI backend

```bash
uvicorn api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 2. Start the Streamlit dashboard

Open another terminal:

```bash
source .venv/bin/activate
streamlit run dashboard/app.py
```

Dashboard:

```text
http://localhost:8501
```

### 3. Run automated tests

```bash
python -m pytest tests/ -v
```

The current prediction pipeline test suite contains four passing tests.

## Features

- Historical stock market data processing
- Exploratory data analysis
- Technical indicator and feature engineering
- Nine-class market regime classification
- Chronological model evaluation
- Market regime-based strategy backtesting
- Transaction-cost sensitivity analysis
- Maximum drawdown and volatility analysis
- FastAPI prediction service
- Interactive Streamlit dashboard
- CSV market data export
- Automated prediction pipeline tests

## Limitations

- The analysis currently focuses on RELIANCE.NS.
- Market regime classification does not guarantee future market performance.
- Strategy backtesting is historical and does not establish future profitability.
- Transaction costs can significantly reduce returns.
- The reported backtest does not yet establish performance after all brokerage, taxes, slippage, and execution effects.
- Model probabilities should not be interpreted as guaranteed or calibrated confidence.

## Disclaimer

This project is developed for educational and research purposes. It is not financial advice or a recommendation to buy or sell securities.

## Author

**Karpaga Ganesh**

AI & Data Science Engineering Student

Interested in Machine Learning, Financial Data Science, and Applied AI.
