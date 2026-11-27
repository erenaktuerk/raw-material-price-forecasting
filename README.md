# Raw Material Price Forecasting

Forecasting monthly product prices using:
- Historical product prices (Preisspiegel)
- Exogenous raw material prices
- Iterative & Direct Multi-Horizon approaches

## Structure
- data/raw → original Excel files
- data/processed → cleaned datasets
- data/interim → feature matrices
- src → production-ready code
- notebooks → exploration
- scripts → pipeline execution

## Quickstart

1. Place Excel files in data/raw
2. Run:

python scripts/run_pipeline.py