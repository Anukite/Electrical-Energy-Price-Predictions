"""Tectigon Academy | Parashikim i çmimit mesatar ditor ALPEX për Kosovën.

Mësim ML: të dhëna -> veçori -> ndarje kohore -> baseline -> RF -> prognozë.
Nuk parashikon tarifat e rregulluara të faturave të familjeve.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES = [
    "lag_1", "lag_2", "lag_7", "lag_14", "avg_7", "avg_14",
    "day_of_week", "month", "is_weekend", "year_sin", "year_cos",
]


@dataclass
class TrainingResult:
    model: RandomForestRegressor
    test_predictions: pd.DataFrame
    mae_model: float
    rmse_model: float
    mae_yesterday: float
    mae_last_week: float
    train_size: int
    test_size: int
    importance: pd.DataFrame


def demo_prices(end_date: date | None = None, days: int = 950) -> pd.DataFrame:
    """Gjeneron të dhëna të SIMULUARA. KURRË nuk janë çmime historike reale."""
    if end_date is None:
        end_date = date.today()
    idx = pd.date_range(end=end_date, periods=days, freq="D")
    rng = np.random.default_rng(42)
    values = []
    err = 0.0
    for d in idx:
        # Modelim artificial i stinëve, ditëve të javës dhe goditjeve në treg.
        winter = 22 * np.cos(2 * np.pi * (d.dayofyear - 15) / 365.25)
        weekday = 6.0 if d.weekday() < 5 else -4.0
        err = 0.72 * err + rng.normal(0, 8.5)
        shock = float(rng.uniform(30, 95)) if rng.random() < 0.035 else 0.0
        downward = float(rng.uniform(15, 35)) if rng.random() < 0.02 else 0.0
        values.append(max(-20.0, 98.0 + winter + weekday + err + shock - downward))
    return pd.DataFrame({"price_eur_mwh": np.round(values, 2)}, index=idx)


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Lexo CSV/XLSX nga Streamlit ose një objekt file-like, pa lidhje interneti."""
    filename = getattr(uploaded_file, "name", "tregu.csv").lower()
    data = uploaded_file.read()
    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        return pd.read_excel(BytesIO(data))
    if not filename.endswith(".csv"):
        raise ValueError("Ngarko CSV ose Excel (.xlsx/.xls).")
    # Eksportet europiane mund të kenë ndarës ; në vend të presjes.
    try:
        return pd.read_csv(BytesIO(data), sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(data), sep=None, engine="python", encoding="cp1252")


def to_numeric_prices(col: pd.Series) -> pd.Series:
    def parse_price(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float, np.integer, np.floating)):
            return float(x)
        v = str(x).strip().replace("€", "").replace(" ", "").replace("\u00a0", "")
        if not v:
            return np.nan
        # 1.234,56 -> 1234.56; 1,234.56 -> 1234.56; 114,50 -> 114.50
        if "," in v and "." in v:
            if v.rfind(",") > v.rfind("."):
                v = v.replace(".", "").replace(",", ".")
            else:
                v = v.replace(",", "")
        elif "," in v:
            v = v.replace(",", ".")
        try:
            return float(v)
        except ValueError:
            return np.nan
    return col.map(parse_price)


def daily_prices_from_table(raw: pd.DataFrame, date_col: str, price_col: str) -> pd.DataFrame:
    """Kthen çdo rresht orar/interval në çmim mesatar ditor, me datat që mungojnë të shënuara NaN."""
    if date_col not in raw.columns or price_col not in raw.columns:
        raise ValueError("Kolonat e zgjedhura nuk gjenden në dokument.")
    try:
        dates = pd.to_datetime(raw[date_col], errors="coerce", dayfirst=True, format="mixed")
    except TypeError:  # tolerancë me versione më të vjetra të pandas
        dates = pd.to_datetime(raw[date_col], errors="coerce", dayfirst=True)
    prices = to_numeric_prices(raw[price_col])
    temp = pd.DataFrame({"date": dates, "price_eur_mwh": prices}).dropna()
    if temp.empty:
        raise ValueError("Nuk u gjet asnjë datë dhe çmim valid. Kontrollo kolonat/formatin.")
    # Për intervale me gjatësi të barabartë: mesatarja aritmetike.
    # Me intervale të ndryshme (p.sh. 15/60 min), nevojitet mesatare e peshuar me kohëzgjatje.
    temp["date"] = temp["date"].dt.tz_localize(None).dt.normalize()
    daily = temp.groupby("date", sort=True)["price_eur_mwh"].mean().to_frame()
    # Frekuenca ditore mban hendekët si NaN, jo si vlera të shpikura.
    daily = daily.asfreq("D")
    return daily


def features_for_dates(data: pd.DataFrame) -> pd.DataFrame:
    s = data["price_eur_mwh"].astype(float)
    ix = data.index
    if not isinstance(ix, pd.DatetimeIndex):
        raise TypeError("Indeksi i të dhënave duhet të jetë DatetimeIndex.")
    f = pd.DataFrame(index=ix)
    f["lag_1"] = s.shift(1)
    f["lag_2"] = s.shift(2)
    f["lag_7"] = s.shift(7)
    f["lag_14"] = s.shift(14)
    f["avg_7"] = s.shift(1).rolling(7, min_periods=7).mean()
    f["avg_14"] = s.shift(1).rolling(14, min_periods=14).mean()
    f["day_of_week"] = ix.dayofweek
    f["month"] = ix.month
    f["is_weekend"] = (ix.dayofweek >= 5).astype(int)
    f["year_sin"] = np.sin(2 * np.pi * ix.dayofyear / 365.25)
    f["year_cos"] = np.cos(2 * np.pi * ix.dayofyear / 365.25)
    f["target"] = s
    return f


def train_and_test(prices: pd.DataFrame) -> TrainingResult:
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Datat duhet të jenë të renditura dhe unike.")
    feats = features_for_dates(prices).dropna(subset=FEATURES + ["target"])
    if len(feats) < 110:
        raise ValueError(
            f"Ka vetëm {len(feats)} ditë të përdorshme pas krijimit të veçorive. "
            "Duhen të paktën 110 (rreth 4-6 muaj të dhëna ditore të plota)."
        )
    split = int(len(feats) * 0.80)
    train, test = feats.iloc[:split], feats.iloc[split:]
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        max_features=0.9,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train["target"])
    pred = model.predict(test[FEATURES])
    test_view = pd.DataFrame({
        "actual": test["target"],
        "prediction": pred,
        "baseline_yesterday": test["lag_1"],
        "baseline_week": test["lag_7"],
    }, index=test.index)
    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    return TrainingResult(
        model=model,
        test_predictions=test_view,
        mae_model=float(mean_absolute_error(test["target"], pred)),
        rmse_model=float(np.sqrt(mean_squared_error(test["target"], pred))),
        mae_yesterday=float(mean_absolute_error(test["target"], test["lag_1"])),
        mae_last_week=float(mean_absolute_error(test["target"], test["lag_7"])),
        train_size=len(train),
        test_size=len(test),
        importance=importance,
    )


def predict_future(prices: pd.DataFrame, model: RandomForestRegressor, days: int = 7) -> pd.DataFrame:
    """Parashikim rekursiv: pas ditës 1, përdor edhe prognozat e ditëve paraprake."""
    if not 1 <= days <= 14:
        raise ValueError("Parashikimi lejohet nga 1 deri në 14 ditë.")
    if prices["price_eur_mwh"].tail(14).isna().any():
        raise ValueError("14 ditët e fundit duhet të kenë të dhëna të plota.")
    history = prices.copy().sort_index()
    records = []
    for _ in range(days):
        next_day = history.index[-1] + pd.Timedelta(days=1)
        placeholder = pd.DataFrame({"price_eur_mwh": [np.nan]}, index=pd.DatetimeIndex([next_day]))
        with_future = pd.concat([history, placeholder])
        x = features_for_dates(with_future).loc[[next_day], FEATURES]
        if x.isna().any().any():
            raise ValueError("Mungojnë ditë historike të nevojshme për këtë parashikim.")
        estimate = float(model.predict(x)[0])
        history.loc[next_day, "price_eur_mwh"] = estimate
        records.append({
            "date": next_day,
            "forecast_eur_mwh": round(estimate, 2),
            "market_equivalent_cent_kwh": round(estimate / 10, 3),
        })
    return pd.DataFrame(records).set_index("date")
