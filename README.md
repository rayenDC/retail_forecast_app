# Retail Forecast App (2025) – FreshRetailNet‑50K Starter

A ready-to-run Streamlit app that forecasts next-day demand, flags stockout risk,
and exports a reorder list (CSV/Excel). Works **online** (Hugging Face dataset) or **offline** (local CSV).

## Quickstart (Windows)
```bat
cd retail_forecast_app
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app_profit_v2.py
```
Then open the left sidebar:
- Toggle **Use offline CSV** (default file: `sample_offline_fresh.csv`)
- Or leave it off to load the online 2025 dataset (requires internet).

## Files
- `app_profit_v2.py` – Streamlit app (offline/online, safety buffer, elasticity, Excel export, top risks)
- `sample_offline_fresh.csv` – small compatible dataset for offline testing
- `app.py` – minimal app from the first version (kept for reference)
- `requirements.txt` – dependencies

## Business metrics inside the app
- **Stockout risk** (by hours out-of-stock)
- **Growth flag** (predicted jump over today)
- **Reorder suggestion** (covers predicted demand growth, with safety buffer)
- **Expected profit delta** (simple proxy for ranking SKUs)
- **Top risky SKUs** view and **Excel export** for managers

## Notes
- If online loading fails (firewall/no internet), switch to **offline CSV** in the sidebar.
- You can replace `sample_offline_fresh.csv` with your own sales export. Just keep the same columns."# retail_forecast_app" 
