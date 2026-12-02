"""Versioni i lehtë për mësim: python lesson_starter.py

Shënim: rezultatet janë nga të dhëna TË SIMULUARA.
"""

import matplotlib.pyplot as plt

from model import demo_prices, predict_future, train_and_test

# 1. Përgatit të dhënat (këtu vetëm simulim edukativ)
prices = demo_prices()
print('DEMO: TË DHËNA TË SIMULUARA, JO ÇMIME REALE TË KOSOVËS.')
print('\n5 ditët e fundit:')
print(prices.tail())

# 2. Trajno RandomForest-in dhe testo në 20% të ditëve të fundit
result = train_and_test(prices)
print('\nModeli: Random Forest')
print(f'Ditë trajnim: {result.train_size}; ditë testim: {result.test_size}')
print(f'MAE Random Forest: {result.mae_model:.2f} €/MWh')
print(f'MAE bazë - dje: {result.mae_yesterday:.2f} €/MWh')
print(f'MAE bazë - java e kaluar: {result.mae_last_week:.2f} €/MWh')

# 3. Testimi vizual: real vs parashikuar (në DEMO, 'real' = vlera e simuluar)
last = result.test_predictions.tail(60)
plt.figure(figsize=(12, 5))
plt.plot(last.index, last['actual'], label='Vlera e simuluar (target)')
plt.plot(last.index, last['prediction'], label='Parashikimi i modelit')
plt.title('TESTIM — TË DHËNA TË SIMULUARA, JO ALPEX REAL')
plt.xlabel('Data')
plt.ylabel('€/MWh')
plt.legend()
plt.tight_layout()
plt.show()

# 4. Parashikimi i 7 ditëve të ardhshme (vetëm shembull me simulim)
print('\nParashikim edukativ për 7 ditët e ardhshme:')
print(predict_future(prices, result.model, days=7))
