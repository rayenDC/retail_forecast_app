import pandas as pd
import numpy as np
import streamlit as st
from datasets import load_dataset
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="FreshRetailNet‑50K – Retail Forecasting", layout="wide")
st.title("🛒 FreshRetailNet‑50K – Demand & Stockout Forecasting")
st.caption("Predict risky SKUs and next‑day demand. Data: FreshRetailNet‑50K (2025)")

@st.cache_data(show_spinner=False)
def get_df(sample_stores=5, sample_products=50):
    ds = load_dataset("Dingdong-Inc/FreshRetailNet-50K")
    df = ds["train"].to_pandas()
    stores = df["store_id"].drop_duplicates().sample(sample_stores, random_state=42)
    df = df[df["store_id"].isin(stores)]
    prods = df["product_id"].drop_duplicates().sample(sample_products, random_state=42)
    df = df[df["product_id"].isin(prods)]
    return df

try:
    df = get_df()
    st.success(f"Loaded rows: {len(df):,}")
except Exception as e:
    st.warning("Failed to load dataset (likely no internet). This minimal app requires online loading.")
    st.code(str(e))
    st.stop()

left, right = st.columns([1,1])
with left:
    store = st.selectbox("Store", sorted(df["store_id"].unique()))
    prod = st.selectbox("Product", sorted(df["product_id"].unique()))
with right:
    only_daytime = st.checkbox("Only 6:00–22:00 hours", value=True)

sdf = df[(df["store_id"] == store) & (df["product_id"] == prod)].copy()
if sdf.empty:
    st.stop()

hours = [f"h{h:02d}" for h in range(24)]
sdf[hours] = pd.DataFrame(sdf["hours_sale"].to_list(), index=sdf.index)
sdf[[f"s{h:02d}" for h in range(24)]] = pd.DataFrame(sdf["hours_stock_status"].to_list(), index=sdf.index)
sdf["date"] = pd.to_datetime(sdf["dt"])
sdf = sdf.sort_values("date")
sdf["y"] = sdf["sale_amount"]
sdf["y_pred_naive"] = sdf["y"].shift(1)
mae = mean_absolute_error(sdf["y"].iloc[1:], sdf["y_pred_naive"].iloc[1:])

st.subheader("Daily sales and naive forecast")
fig, ax = plt.subplots()
ax.plot(sdf["date"], sdf["y"], label="actual")
ax.plot(sdf["date"], sdf["y_pred_naive"], label="naive-1day")
ax.legend()
st.pyplot(fig)
st.caption(f"MAE (naive): {mae:.4f}")