# Stock Price Forecasting Engine (CLI)

A Command Line Interface application for forecasting stock market prices using **Machine Learning (Linear Regression)**.

The project implements and compares three different time series forecasting strategies: **Direct**, **Recursive** and **Direct Multi-Step**, dealing with live market data from Yahoo Finance.

![Project Screenshot](forecast_screenshot.png)
*(Example: Forecasting NVDA stock price with Recursive Strategy and dynamic error estimation)*

## Key Features

* **Real-Time Data:** Fetches live historical data using `yfinance` API.
* **Advanced Feature Engineering:**
    * **Lag Features:** Captures temporal dependencies (t-1, t-2, ...) to predict future prices.
    * **Rolling Windows:** Simple Moving Averages (SMA 5, SMA 20) to detect trends.
* **Three Forecasting Strategies:**
    1. **Direct Forecasting:** Predicting a specific target point in the future.
    2. **Recursive Forecasting:** Iterative prediction where model outputs become inputs for the next step.
    3. **Direct Multi-Step Forecasting:** Training specialized models for each specific future time horizon.
* **Risk Estimation:** Calculates dynamic error accumulation using the **Square Root of Time Rule** to provide a realistic error margin for the forecast horizon.
* **Robust Error Handling:** Validates tickers and handles API failures gracefully.

## Project Structure

```text
stock-forecast-cli/
├── main.py               # Main application logic
├── requirements.txt      # Dependencies
├── README.md             # Documentation
├── forecast_screenshot.png # Plot preview
└── cli_view.png          # Interface preview
```

## Tech Stack

* **Python 3.x**
* **Pandas:** Data manipulation.
* **Scikit-learn:** Machine Learning (Linear Regression implementation).
* **Matplotlib:** Visualization of history and predictions.
* **Yfinance:** Financial data API.

## Installation & Usage

1. **Clone the repository:**
```bash
git clone https://github.com/k-cisinski/stock-forecast-cli.git
cd stock-forecast-cli
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the application:**
```bash
python main.py
```

![User Interface](cli_view.png)
*(User Interface: Strategy selection menu and prediction output)*

4. **Follow the on-screen instructions:**
    * Enter a valid ticker.
    * Choose a forecasting strategy from menu.
    * Analyze the generated plot.

## Technical Details

### Why Linear Regression?
While deep learning models are popular, I chose **Linear Regression** to demonstrate the importance of **Feature Engineering** in time series. By transforming the time series problem into a supervised learning problem (using lags and rolling means), even a simple linear model can capture local trends effectively.

### Error Propagation Logic
In the **Recursive Strategy**, prediction errors accumulate. Instead of linear summation, this project utilizes the financial standard **Square Root of Time Rule** to estimate the `Cone of Uncertainty`. This provides a more realistic confidence interval for long term predictions.

## Future Improvements

* Implementation of **ARIMA** or **Prophet** models for better seasonality handling.
* Adding **RSI** and **Volume** as additional features.

---
*Created by Krystian Cisiński*

