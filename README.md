# Digital Marketing Campaign Performance Suite

An interactive analytics dashboard for reviewing campaign outcomes, comparing audience and placement performance, and planning budget scenarios from historical campaign data.

## Dashboard

- **Performance overview:** revenue, ad spend, profit after ad spend, return on ad spend, trend chart, break-even gauge, conversions, and cost per conversion.
- **Channel & audience:** engagement segment efficiency, creative format revenue, and leading publisher placements.
- **Campaign comparison:** rank campaigns by revenue, profit, or ROAS; review the scorecard and download it as CSV.
- **Budget planner:** estimate campaign revenue from the saved model. If the model cannot load, the planner labels its historical return benchmark fallback.

The sidebar filters reporting period, campaign, and audience segment. Profit subtracts advertising spend only; it does not include other business costs. Forecasts are directional planning estimates, not guaranteed outcomes.

## Run locally

Python 3.10 or newer is recommended.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501` if it does not open automatically.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository, including `app.py`, `requirements.txt`, `packages.txt`, the CSV data, and the model file.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entrypoint.
3. Select the Python version used for local development in Advanced settings, then deploy.

Community Cloud installs Python packages from `requirements.txt` and optional Linux packages from `packages.txt`. See the [Streamlit dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) and [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Project files

- `app.py` - Streamlit dashboard
- `online_advertising_performance_data.csv` - campaign history
- `best_advertising_model.pkl` - trained revenue model used by the planner when compatible
- `requirements.txt` - dashboard and deployment packages
- `requirements-training.txt` - optional model-training and analysis packages
- `packages.txt` - Linux system package for LightGBM deployments

To retrain models or regenerate analysis outputs locally, install `requirements-training.txt` and run `python model_training.py`. The app still opens when the saved model is unavailable; the planner then uses a historical return estimate and labels that method.

## How to present the project

A concise walkthrough for a portfolio review:

1. **Start with the business question:** which campaigns create revenue efficiently, and how should spend be planned?
2. **Explain the scorecard:** ROAS is total attributed revenue divided by total ad spend; profit here is revenue minus ad spend; neither includes other operating costs.
3. **Show the evidence:** use the trend, audience, creative, and placement views to compare observed results. Aggregated rates use summed numerators and denominators rather than averaging row-level percentages.
4. **Explain the forecast:** the model predicts revenue from campaign setup and expected operating inputs. It excludes post-outcome sales and revenue-derived fields to reduce target leakage. The planner shows its method and fallback clearly.
5. **State the limit:** the dataset is historical and observational, so the analysis supports planning but does not establish that changing spend will cause a particular outcome.