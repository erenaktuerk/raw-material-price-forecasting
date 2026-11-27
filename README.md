# Raw Material Price Forecasting

Professional Context

This project was originally developed as part of my professional work as a Data Architect / Data Engineer at Wego Systembaustoffe GmbH, addressing a real-world industrial use case in procurement and product price forecasting.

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
