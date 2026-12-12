# Historical Correlations

## Overview
Explain what historical datasets or time series this project analyzes, what relationships or correlations it tests, and the practical question or hypothesis behind the build.

## Project Structure
```text
Historical-Correlations/
├── data/               # Raw and processed historical datasets
├── src/                # Data loading, cleaning, alignment, and correlation scripts
├── outputs/            # Generated tables, plots, or summary reports
├── requirements.txt    # Python/environment dependencies
└── README.md
```

## How It Works
1. **Data Ingestion:** Load raw historical series from local files or external sources and normalize timestamps/dates.
2. **Preprocessing & Alignment:** Handle missing values, resampling/frequency alignment, returns/differencing, or normalization.
3. **Correlation & Statistical Analysis:** Compute correlation metrics (e.g., rolling, lagged, or cross-sectional correlations) and evaluate statistical significance or regime shifts.
4. **Output & Reporting:** Export results, charts, or summary statistics to disk.

## Installation & Setup
```bash
git clone [https://github.com/molachkar/Historical-Correlations.git](https://github.com/molachkar/Historical-Correlations.git)
cd Historical-Correlations
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
# Run the main pipeline or analysis script
python src/main.py
```

## Configuration & Parameters
- **Data Sources:** Specify input file paths, tickers, or macroeconomic series.
- **Date Range:** Define start and end dates for the historical backtest/window.
- **Lookback Windows:** Set rolling window lengths (e.g., 30-day, 90-day, 252-day) and lag intervals.
- **Thresholds:** Document significance levels ($p$-value cutoffs) or correlation regime thresholds.

## Limitations & Notes
- **Correlation vs. Causation:** Statistical correlation measures co-movement, not causal direction.
- **Non-Stationarity:** Raw price or level series often exhibit spurious correlation; ensure returns or differenced series are evaluated where appropriate.
- **Data Gaps & Alignment:** Account for holiday calendars, missing observations, and timezone mismatches across assets or sources.
