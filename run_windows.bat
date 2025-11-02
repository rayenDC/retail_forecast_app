@echo off
cd /d %~dp0
python -m venv .venv
call .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app_profit_v2.py