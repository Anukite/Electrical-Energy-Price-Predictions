"""Nis aplikacionin: streamlit run app.py"""

from datetime import date

import pandas as pd
import streamlit as st

from model import (
    demo_prices,
    daily_prices_from_table,
    predict_future,
    read_uploaded_file,
    train_and_test,
)

st.set_page_config(page_title="Tectigon | Kosovo Energy AI", page_icon="⚡", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
header[data-testid="stHeader"] {background: transparent;}
</style>
""", unsafe_allow_html=True)

st.title("⚡ Kosovo Energy Price Predictor")
st.caption("TECTIGON ACADEMY  ·  PYTHON + MACHINE LEARNING  ·  DATA SCIENCE")
st.write("Model edukativ për parashikimin e **çmimit mesatar ditor në tregun e energjisë në Kosovë** (€/MWh).")
st.info("**Dallim i rëndësishëm:** Çmimi i tregut ALPEX nuk është tarifa e faturës së familjeve në Kosovë.")

mode = st.sidebar.radio(
    "Burimi i të dhënave",
    ["🧪 Demonstrim me të dhëna të simuluara", "📂 Ngarko të dhëna reale CSV/Excel"],
)
horizon = st.sidebar.slider("Sa ditë të parashikohen?", 1, 14, 7)
st.sidebar.markdown("**Burimi zyrtar:** [ALPEX – Market Results](https://alpex.al/market-results/)")
st.sidebar.caption("Për model me të dhëna reale nevojiten disa muaj seri historike, jo vetëm një ditë.")

if mode.startswith("🧪"):
    prices = demo_prices()
    st.warning("**DEMO / SIMULIM:** Seria e përdorur këtu është krijuar artificialisht për ushtrime. Rezultatet nuk përfaqësojnë çmime reale apo prognoza të besueshme të Kosovës.")
    label_source = "Simulim edukativ"
else:
    upload = st.file_uploader("Ngarko tabelën historike të eksportuar nga ALPEX (CSV ose Excel)", type=["csv", "xlsx", "xls"])
    if upload is None:
        st.markdown("""
        **Formati më i thjeshtë i CSV-së:**
        
        ```csv
        Date,KS MCP (€/MWh)
        2026-10-19,92.40
        2026-10-20,104.60
        2026-10-21,122.05
        ```
        
        Mund të ngarkosh edhe rreshta orarë: aplikacioni i grupon sipas datës dhe llogarit mesataren ditore.
        **Këto tre vlera janë vetëm shembull formati, jo dataset trajnimi.**
        """)
        st.stop()
    try:
        table = read_uploaded_file(upload)
        st.subheader("1. Shiko të dhënat që u ngarkuan")
        st.dataframe(table.head(10), use_container_width=True)
        cols = list(table.columns)
        def guess_column(options, hints):
            for i, col in enumerate(options):
                name = str(col).strip().lower()
                if any(h in name for h in hints):
                    return i
            return 0
        x, y = st.columns(2)
        with x:
            date_column = st.selectbox("Kolona e datës", cols, index=guess_column(cols, ["date", "data", "dita", "delivery"]))
        with y:
            price_column = st.selectbox("Kolona e çmimit të KOSOVËS (€/MWh)", cols, index=guess_column(cols, ["ks mcp", "xk", "kosovo", "price_eur_mwh", "price"]))
        prices = daily_prices_from_table(table, date_column, price_column)
        label_source = f"Të dhëna të ngarkuara: {upload.name}"
        missing = int(prices["price_eur_mwh"].isna().sum())
        if missing:
            st.warning(f"U identifikuan {missing} ditë pa të dhëna në seri. Nuk i kemi plotësuar me numra të shpikur; disa rreshta trajnimi mund të përjashtohen.")
    except Exception as exc:
        st.error(f"Gabim gjatë leximit: {exc}")
        st.stop()

st.subheader("2. Eksplorimi i çmimeve historike")
left, middle, right = st.columns(3)
left.metric("Burimi", label_source)
middle.metric("Ditë me të dhëna", f"{int(prices['price_eur_mwh'].notna().sum()):,}")
right.metric("Çmimi i fundit (€/MWh)", f"{prices['price_eur_mwh'].dropna().iloc[-1]:.2f}")
st.line_chart(prices.tail(180), y="price_eur_mwh", x_label="Data", y_label="€/MWh", use_container_width=True)

try:
    result = train_and_test(prices)
except ValueError as exc:
    st.error(str(exc))
    st.markdown("**Zgjidhja:** siguro të dhëna ditore për të paktën 4–6 muaj. Skedari demonstrues i përfshin; mostra e një dite ALPEX nuk mjafton.")
    st.stop()

st.subheader("3. Trajnimi dhe vlerësimi i Machine Learning")
st.write(f"Pa përzier të ardhmen me të kaluarën: **{result.train_size} ditë për trajnim** dhe **{result.test_size} ditë të fundit për testim**.")
a, b, c, d = st.columns(4)
a.metric("MAE – Random Forest", f"{result.mae_model:.2f} €/MWh")
b.metric("RMSE – Random Forest", f"{result.rmse_model:.2f} €/MWh")
c.metric("MAE – çmimi i djeshëm", f"{result.mae_yesterday:.2f} €/MWh")
d.metric("MAE – para 7 ditësh", f"{result.mae_last_week:.2f} €/MWh")

if result.mae_model < min(result.mae_yesterday, result.mae_last_week):
    st.success("Në periudhën e testimit, modeli ML kishte MAE më të ulët sesa të dy metodat naive.")
else:
    st.warning("Në periudhën e testimit, modeli ML NUK e mundi metodën naive më të mirë. Kjo është një gjetje e vlefshme shkencore: duhen më shumë veçori ose një model tjetër.")

st.markdown("**Çmimi real krahasuar me parashikimin, në ditët e testit**")
st.line_chart(result.test_predictions[["actual", "prediction"]], x_label="Data", y_label="€/MWh")
st.caption("Vlerësim historik: çdo parashikim ditor përdor vetëm çmimet e ditëve paraprake. Nuk është vlerësim i veçantë për 7 ditë përpara.")

left, right = st.columns([1, 1])
with left:
    st.markdown("**Sa ndikojnë veçoritë sipas modelit?**")
    st.bar_chart(result.importance.set_index("feature"), y="importance")
with right:
    st.markdown("**10 parashikime nga periudha e testit**")
    st.dataframe(result.test_predictions.tail(10).round(2), use_container_width=True)

st.subheader("4. Parashikimi i ditëve të ardhshme")
try:
    forecast = predict_future(prices, result.model, days=horizon)
    st.line_chart(
        pd.concat([
            prices["price_eur_mwh"].tail(28).rename("historik"),
            forecast["forecast_eur_mwh"].rename("parashikim"),
        ], axis=1),
        x_label="Data", y_label="€/MWh", use_container_width=True,
    )
    st.dataframe(forecast.rename(columns={
        "forecast_eur_mwh": "Prognoza €/MWh",
        "market_equivalent_cent_kwh": "Ekuivalenti ct/kWh (JO tarifë familjare)",
    }), use_container_width=True)
    st.download_button(
        "⬇️ Shkarko parashikimin CSV",
        forecast.to_csv(index_label="date").encode("utf-8-sig"),
        file_name="prognoza_kosove.csv",
        mime="text/csv",
    )
except ValueError as exc:
    st.error(str(exc))

st.caption(
    "Kufizime: model vetëm nga historiku i çmimeve dhe kalendari; pa parashikim moti, kërkese, "
    "importe, ndërprerje apo kapacitete prodhuese. Për ditët 2–14 gabimet mund të akumulohen. "
    "Vetëm për mësim, jo vendime tregtare ose fatura."
)
