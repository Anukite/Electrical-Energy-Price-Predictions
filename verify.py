"""Test i shpejtë pa Streamlit: python verify.py"""
from datetime import date
from io import BytesIO

import numpy as np
import pandas as pd

from model import demo_prices, daily_prices_from_table, predict_future, train_and_test

prices = demo_prices(end_date=date(2026, 10, 21))
result = train_and_test(prices)
forecast = predict_future(prices, result.model, 7)
assert len(forecast) == 7
assert str(forecast.index[0].date()) == "2026-10-22"
assert np.isfinite(forecast["forecast_eur_mwh"]).all()
assert len(result.test_predictions) > 150

# Tabela orare e ALPEX duhet të bëhet një rresht për ditë.
sample = pd.DataFrame({
    "Date": ["21 Oct 2026", "21 Oct 2026", "22 Oct 2026"],
    "KS MCP (€/MWh)": ["122.05", "105,20", "95.80"],
})
clean = daily_prices_from_table(sample, "Date", "KS MCP (€/MWh)")
assert len(clean) == 2
assert abs(clean.iloc[0, 0] - 113.625) < 1e-8
assert abs(clean.iloc[1, 0] - 95.80) < 1e-8

# Vigjilenca kundër data leakage: dita e parë e feature nuk ka lag.
from model import features_for_dates
f = features_for_dates(prices)
assert np.isnan(f.iloc[0]["lag_1"])
assert np.isnan(f.iloc[13]["avg_14"])
assert abs(f.iloc[14]["avg_14"] - prices.iloc[:14, 0].mean()) < 1e-8

print("TESTET KALUAN ✅")
print(f"Trajnim: {result.train_size} | Testim: {result.test_size}")
print(f"MAE Random Forest: {result.mae_model:.2f} €/MWh")
print(f"MAE çmimi djeshëm: {result.mae_yesterday:.2f} €/MWh")
print(f"MAE para 7 ditësh: {result.mae_last_week:.2f} €/MWh")
print("\nParashikimi EDUKATIV 7 ditë:")
print(forecast.to_string())
