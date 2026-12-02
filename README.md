# ⚡ Kosovo Energy Price Predictor — Tectigon Academy

Projekt praktik për Python, Data Science dhe Machine Learning.

## Çfarë parashikon?

**Çmimin mesatar ditor të tregut të energjisë për Kosovën në €/MWh**, jo tarifën e energjisë të faturuar familjeve. Për modelin me të dhëna reale përdor kolonën e Kosovës `KS MCP (€/MWh)` nga tregu **Day-Ahead** i ALPEX. Mos e përziej me tabelat _intraday_. Për çdo ditë përdor të gjitha intervalet orare/MTU dhe përllogarit mesataren ditore.

Burimi: https://alpex.al/market-results/ dhe https://alpex.al/day-ahead-market/

## Nisja në Windows (CMD / PowerShell)

1. Instalo Python 3.11+ dhe kontrollo `py --version`.
2. Hape folderin në VS Code ose terminal.
3. Krijo mjedisin virtual:

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Instalo libraritë:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Kontrollo modelin:

   ```powershell
   python verify.py
   ```

6. Nëse do mësimin në terminal + grafikun Matplotlib, provo:

   ```powershell
   python lesson_starter.py
   ```

7. Nise dashboard-in:

   ```powershell
   python -m streamlit run app.py
   ```

   Zakonisht hapet te `http://localhost:8501`.

## Me të dhëna reale

1. Merr seri historike (minimum rreth 4–6 muaj ditë të plota) nga **ALPEX Market Results**, duke zgjedhur segmentin **Day-Ahead Market** dhe kolonën **KS MCP (€/MWh)**.
2. Eksporto si CSV/Excel; nëse faqja lejon vetëm eksport për një interval/datë, bashko ditët në të njëjtin CSV me rreshtat e tyre MTU.
3. Zgjidh në Streamlit `Ngarko të dhëna reale CSV/Excel`.
4. Zgjidh kolonën e datës dhe kolonën `KS MCP (€/MWh)`. Aplikacioni agregaton çdo ditë automatikisht.

Format i rekomanduar (çmimet më poshtë janë **shembull formati, jo historik real**):

```csv
Date,KS MCP (€/MWh)
2026-10-19,95.40
2026-10-20,113.20
2026-10-21,122.05
```

**Skedari `alpex_21_tetor_2026_mostre.csv` ka çmimet e publikuara për 24 MTU në 21.10.2026**, sipas tabelës së parë në faqen zyrtare ALPEX Market Results, e verifikuar më 21.10.2026. Ky skedar është shembull real i formatit, POR ka vetëm një ditë dhe nuk mjafton për të trajnuar modelin. Sigurohu në faqen ALPEX që segmenti i zgjedhur është Day-Ahead (mund të ketë disa tabela segmentesh).

## Si punon modeli?

1. `model.py`: krijon ose pastron të dhënat në çmime mesatare ditore.
2. `features_for_dates`: ndërton `lag_1`, `lag_2`, `lag_7`, `lag_14`, mesataret 7/14-ditore, muaji, dita e javës, fundjava dhe stinët (sin/cos).
3. 80% e ditëve më të hershme = trajnim. 20% e ditëve më të fundit = testim. Nuk përdoret `train_test_split(shuffle=True)`.
4. Modeli është `RandomForestRegressor`, krahasuar me dy baseline: _çmimi i djeshëm_ dhe _çmimi para 7 ditësh_.
5. Raporton **MAE** dhe **RMSE** në €/MWh. Nëse modeli ML nuk e mposht baseline-in, kjo shfaqet qartë.
6. Për 1–14 ditë përpara, modelon në mënyrë **rekursive** (dita 2 përdor pjesërisht vlerën e parashikuar për ditën 1). Gabimet mund të rriten me horizontin.

## Kufizime të rëndësishme

- Të dhënat **DEMO janë krejtësisht të simuluara**, të krijuara me random seed për qëndrueshmëri. Rezultatet e tyre nuk demonstrojnë saktësi të modelit në tregun real.
- Tregu ALPEX i energjisë është ndryshe nga tarifat e rregulluara të amvisërive nga ZRRE.
- Modeli nuk ka motin, konsumin, prodhimin, importet/eksportet, çmimet e karburanteve apo ndërprerjet në termocentrale; kjo e kufizon saktësinë.
- Për intervale jo të barabarta në kohëzgjatje duhen pesha; importuesi aktual llogarit mesataren aritmetike të çmimeve për rresht. Mos bashko segmentet e tregut.
- Në seri me ditë të mungura, mungesat mbeten NaN dhe modelit i hiqen rreshtat që nuk i kanë lag-ët e nevojshëm; për të parashikuar kërkohen 14 ditët e fundit të plota.
- Asnjë çmim i ardhshëm nuk garantohet. Nuk ka intervale të kalibruara pasigurie.

## Materialet

- `app.py`: dashboard interaktiv me Streamlit
- `model.py`: pastrimi i të dhënave + veçoritë + ML + parashikimi
- `verify.py`: testi i funksionimit pa ndërfaqe
- `lesson_starter.py`: version i shkurtër për të shpjeguar kodin hap-pas-hapi
- `demo_data_SIMULUAR.csv`: të dhëna artificiale për ushtrim me CSV
- `grafik_demo_SIMULUAR.png`: grafik shembull i testimit të modelit
- `alpex_21_tetor_2026_mostre.csv`: një ditë të dhëna publike ALPEX (nuk mjafton për trajnim)
- `requirements.txt`: libraritë
