
# CabCast 🚕
### NYC Taxi Demand Forecasting & Historical Mobility Intelligence Platform

CabCast is an end-to-end Data Engineering and MLOps platform that forecasts hourly NYC taxi demand across taxi zones for the next 24 hours.

## Core Capabilities
- Automated taxi data ingestion using Apache Airflow
- Bronze, Silver and Gold data processing architecture
- Data Quality Guard & Quarantine with schema, record, and duplicate auditing
- Demand forecasting using LightGBM with Confidence-Aware Mondrian CQR prediction intervals
- Experiment tracking, MLflow Registry, and Champion–Challenger governance with human approval gates
- Forecast API using FastAPI
- Data and model monitoring using batch quality, PSI/TVD drift, and quarantine audits
- Interactive dashboard using Streamlit
- Interactive NYC TLC taxi-zone demand map with filter-aware historical analytics

## Technology Stack
Python | Airflow | Parquet | DuckDB | PyArrow | GeoPandas | LightGBM | MLflow | FastAPI | Plotly | Streamlit | Docker

## Documentation
- [Deployment guide (Free-tier cloud & CI/CD)](DEPLOYMENT.md)
- [Dashboard guide](docs/dashboard.md)
- [MLOps, uncertainty, and Champion–Challenger governance](docs/mlops.md)
- [Forecast API contract](docs/api.md)
- [Monitoring, drift, and Data Quality Guard & Quarantine](docs/monitoring.md)

## Production Deployment Architecture
- **Frontend:** Streamlit Community Cloud (`src/dashboard/app.py`, connecting to backend via `CABCAST_API_URL`)
- **Backend API:** Render Free Web Service via Docker (`src.api.main:app`, server-side `CARTO_API_KEY` proxy, LightGBM + Mondrian CQR inference)
- **CI/CD:** GitHub Actions (`.github/workflows/ci-cd.yml`) running tests, import/startup checks, and gated Render deploy hook on `main`

## Project Status
Complete — four consolidated workspaces: Command Center, Mobility Intelligence (interactive NYC taxi-zone demand map, historical patterns, and forecast hotspots), Forecast Studio (with calibrated uncertainty), and MLOps Observatory (Registry, Champion–Challenger governance, Data Quality Guard, and historical drift). Taxi activity shown is historical through December 2022; no live fleet feed is connected.
