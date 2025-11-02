import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
import json

st.set_page_config(page_title="Retail Forecasting – Profit Focus", layout="wide")
st.title("🛒 FreshRetailNet‑50K – Forecast & Reorder (Profit Mode)")
st.caption("Predict next‑day demand, flag stockout risk, simulate discounts, and export reorder lists.")

# ---------- Helpers ----------
def _maybe_parse_json_list(series):
    return series.apply(lambda x: json.loads(x) if isinstance(x, str) else x)

@st.cache_data(show_spinner=False)
def get_df(sample_stores=5, sample_products=50, seed=42, offline=False, local_csv_path=None):
    if offline and local_csv_path:
        df = pd.read_csv(local_csv_path)
        df["hours_sale"] = _maybe_parse_json_list(df["hours_sale"])
        df["hours_stock_status"] = _maybe_parse_json_list(df["hours_stock_status"])
    else:
        from datasets import load_dataset
        ds = load_dataset("Dingdong-Inc/FreshRetailNet-50K")
        df = ds["train"].to_pandas()

    # sample to keep UI responsive
    stores = df["store_id"].drop_duplicates().sample(min(sample_stores, df["store_id"].nunique()), random_state=seed)
    df = df[df["store_id"].isin(stores)]
    prods = df["product_id"].drop_duplicates().sample(min(sample_products, df["product_id"].nunique()), random_state=seed)
    df = df[df["product_id"].isin(prods)]
    return df

# --- Data source selection (Sidebar) ---
st.sidebar.header("Data Source")
use_offline = st.sidebar.checkbox("Use offline CSV", value=True)
local_csv = st.sidebar.text_input("CSV path", value="sample_offline_fresh.csv" if use_offline else "")
sample_stores = st.sidebar.slider("Sample stores", 1, 10, 4, 1)
sample_products = st.sidebar.slider("Sample products", 10, 200, 80, 10)

try:
    df = get_df(sample_stores=sample_stores, sample_products=sample_products, offline=use_offline, local_csv_path=local_csv)
    st.success(f"Loaded rows: {len(df):,}")
except Exception as e:
    st.warning("Failed to load data. Check internet (online) or CSV path (offline).")
    st.code(str(e))
    st.stop()

# --- Controls ---
left, right = st.columns([1,1])
with left:
    store = st.selectbox("Store", sorted(df["store_id"].unique()))
    prod = st.selectbox("Product", sorted(df["product_id"].unique()))
with right:
    daytime_only = st.checkbox("Only 6:00–22:00 stockout hours", value=True)
    stockout_threshold = st.slider("Flag stockout risk if stockout hours today ≥", 0, 17, 3)
    growth_threshold = st.slider("Flag growth risk if predicted demand is ≥ current × (1 + ...)", 0.0, 1.0, 0.15, 0.05)

# --- Prepare selected SKU ---
sdf = df[(df["store_id"] == store) & (df["product_id"] == prod)].copy()
if sdf.empty:
    st.stop()

hours = [f"h{h:02d}" for h in range(24)]
scols = [f"s{h:02d}" for h in range(24)]
sdf[hours] = pd.DataFrame(sdf["hours_sale"].to_list(), index=sdf.index)
sdf[scols] = pd.DataFrame(sdf["hours_stock_status"].to_list(), index=sdf.index)
sdf["date"] = pd.to_datetime(sdf["dt"])
sdf.sort_values("date", inplace=True)

# Features
sdf["dow"] = sdf["date"].dt.dayofweek
sdf["doy"] = sdf["date"].dt.dayofyear
sdf["y"] = sdf["sale_amount"]
sdf["lag1"] = sdf["y"].shift(1)
day_cols = [f"s{h:02d}" for h in range(6, 23)] if daytime_only else scols
sdf["stockout_hours"] = sdf[day_cols].sum(axis=1)

# Naive
sdf["y_pred_naive"] = sdf["y"].shift(1)
naive_mae = mean_absolute_error(sdf["y"].iloc[1:], sdf["y_pred_naive"].iloc[1:])

# Simple per-SKU model
mdl_df = sdf.dropna(subset=["lag1"]).copy()
X = mdl_df[["lag1", "dow", "doy"]].values
y = mdl_df["y"].values
model = LinearRegression().fit(X, y)

last = sdf.iloc[-1:]
x_next = np.array([[last["y"].values[0], int(last["dow"].values[0]+1) % 7, int(last["doy"].values[0]+1) % 366]])
y_pred_next = float(model.predict(x_next)[0])
y_today = float(last["y"].values[0])

# Plot
st.subheader("Daily sales: actual vs naive")
fig, ax = plt.subplots()
ax.plot(sdf["date"], sdf["y"], label="actual")
ax.plot(sdf["date"], sdf["y_pred_naive"], label="naive-1day")
ax.legend()
st.pyplot(fig)
st.caption(f"Naive MAE: {naive_mae:.4f} | Simple model next‑day prediction: {y_pred_next:.3f} units")

# Profit inputs + safety buffer
st.subheader("Profit & Policy")
colA, colB, colC, colD = st.columns(4)
with colA:
    unit_margin = st.number_input("Unit margin (per unit)", min_value=0.0, value=2.0, step=0.1)
with colB:
    holding_cost = st.number_input("Holding cost per unit", min_value=0.0, value=0.15, step=0.05)
with colC:
    safety_buffer = st.slider("Safety buffer (+%)", 0.0, 0.5, 0.10, 0.05)
with colD:
    service_target = st.slider("Max stockout hours (target)", 0, 17, 1)

growth_flag = y_pred_next >= y_today * (1 + growth_threshold)
stockout_flag = int(last["stockout_hours"].values[0]) >= stockout_threshold

reorder_qty = max(0.0, y_pred_next - y_today) * (1 + safety_buffer)
expected_profit = unit_margin * min(reorder_qty, y_pred_next) - holding_cost * max(0.0, reorder_qty - y_pred_next)

st.subheader("Recommendation for this SKU (tomorrow)")
st.write({
    "store_id": int(store),
    "product_id": int(prod),
    "today_sales": round(y_today, 3),
    "predicted_sales_next": round(y_pred_next, 3),
    "stockout_hours_today": int(last["stockout_hours"].values[0]),
    "growth_flag": bool(growth_flag),
    "stockout_flag": bool(stockout_flag),
    "reorder_qty_suggestion": round(reorder_qty, 2),
    "expected_profit_delta": round(expected_profit, 2)
})

# --- Elasticity (discount impact) ---
st.subheader("Price Experiment (Discount Simulation)")
elasticity = None
try:
    mdl_df2 = mdl_df.dropna(subset=["discount"]).copy()
    X2 = mdl_df2[["lag1","dow","doy","discount"]].values
    y2 = mdl_df2["y"].values
    m2 = LinearRegression().fit(X2, y2)
    elasticity = float(m2.coef_[-1])
    st.caption(f"Estimated elasticity (Δsales per +1.0 discount): {elasticity:.3f}")
except Exception as _:
    st.caption("Not enough data to estimate elasticity here.")

sim_discount = st.slider("Simulate discount change (Δ from current)", -0.3, 0.3, 0.0, 0.05)
if elasticity is not None:
    y_pred_next_sim = max(0.0, y_pred_next + elasticity * sim_discount)
    expected_profit_sim = unit_margin * min(reorder_qty, y_pred_next_sim) - holding_cost * max(0.0, reorder_qty - y_pred_next_sim)
    st.caption(f"Simulated next-day sales: {y_pred_next_sim:.2f} | Profit delta (sim): {expected_profit_sim:.2f}")

# --- Store-wide table and exports ---
st.subheader("📤 Export a Reorder List")
sample_n = st.slider("How many products from this store to include", 5, 100, 20, 5)

store_df = df[df["store_id"] == store].copy()
pp = store_df["product_id"].drop_duplicates().sample(min(sample_n, store_df["product_id"].nunique()), random_state=42)
store_df = store_df[store_df["product_id"].isin(pp)]

def sku_summary(g):
    g = g.copy()
    g[hours] = pd.DataFrame(g["hours_sale"].to_list(), index=g.index)
    g[scols] = pd.DataFrame(g["hours_stock_status"].to_list(), index=g.index)
    g["date"] = pd.to_datetime(g["dt"])
    g.sort_values("date", inplace=True)
    g["dow"] = g["date"].dt.dayofweek
    g["doy"] = g["date"].dt.dayofyear
    g["y"] = g["sale_amount"]
    g["lag1"] = g["y"].shift(1)
    dcols = [f"s{h:02d}" for h in range(6,23)] if daytime_only else scols
    g["stockout_hours"] = g[dcols].sum(axis=1)
    gg = g.dropna(subset=["lag1"])
    if gg.empty:
        return None
    m = LinearRegression().fit(gg[["lag1","dow","doy"]], gg["y"])
    last = g.iloc[-1:]
    xnext = np.array([[last["y"].values[0], int(last["dow"].values[0]+1) % 7, int(last["doy"].values[0]+1) % 366]])
    yhat = float(m.predict(xnext)[0])
    ytoday = float(last["y"].values[0])
    so_today = int(last["stockout_hours"].values[0])
    growth = yhat >= ytoday * (1 + growth_threshold)
    stockrisk = so_today >= stockout_threshold
    reorder = max(0.0, yhat - ytoday) * (1 + safety_buffer)
    exp_profit = unit_margin * min(reorder, yhat) - holding_cost * max(0.0, reorder - yhat)
    return {
        "store_id": int(g["store_id"].iloc[0]),
        "product_id": int(g["product_id"].iloc[0]),
        "today_sales": round(ytoday,3),
        "predicted_sales_next": round(yhat,3),
        "stockout_hours_today": so_today,
        "growth_flag": bool(growth),
        "stockout_flag": bool(stockrisk),
        "reorder_qty_suggestion": round(reorder,2),
        "expected_profit_delta": round(exp_profit,2)
    }

export_rows = []
for pid, g in store_df.groupby("product_id"):
    row = sku_summary(g)
    if row is not None:
        export_rows.append(row)

export_df = pd.DataFrame(export_rows).sort_values(["stockout_flag","expected_profit_delta"], ascending=[False, False])
st.dataframe(export_df)

# CSV
csv_bytes = export_df.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download reorder_list.csv", data=csv_bytes, file_name="reorder_list.csv", mime="text/csv")

# Excel
import io
to_excel = st.button("⬇️ Prepare Excel (then click to save)")
if to_excel:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        export_df.to_excel(writer, index=False, sheet_name="reorder")
    st.download_button("Save Excel file", data=buf.getvalue(), file_name="reorder_list.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# Top risky SKUs
st.subheader("⚠️ Top Risky SKUs Today")
top_n = st.slider("Show top risky SKUs", 5, 50, 10, 5)
at_risk = export_df[export_df["stockout_flag"]].head(top_n)
st.dataframe(at_risk)