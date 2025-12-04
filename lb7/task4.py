import datetime
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn import covariance, cluster
import yfinance as yf
import pandas as pd
import os


def generate_mock_data(symbol_map, n_days=500):
    """Генерує випадкові котирування з чіткими групами поведінки"""
    print("\n[УВАГА] Увімкнено режим генерації синтетичних даних (через помилку мережі).")

    symbols = list(symbol_map.keys())
    np.random.seed(42)

    close_data = {}
    open_data = {}

    trends = [np.cumsum(np.random.randn(n_days)) for _ in range(5)]

    for i, sym in enumerate(symbols):
        sector_id = i % 5
        base_trend = trends[sector_id]

        noise = np.random.randn(n_days) * 1.5
        price_path = 100 + base_trend * 2 + noise

        close_data[sym] = price_path
        open_data[sym] = price_path - np.random.randn(n_days) * 0.8

    return pd.DataFrame(close_data), pd.DataFrame(open_data)




input_file = 'company_symbol_mapping.json'

company_symbols_map = {
    "AAPL": "Apple", "MSFT": "Microsoft", "AMZN": "Amazon", "GOOGL": "Google",
    "NVDA": "NVIDIA", "TSLA": "Tesla", "META": "Meta", "JPM": "JPMorgan",
    "V": "Visa", "WMT": "Walmart", "PG": "Procter & Gamble", "XOM": "Exxon Mobil",
    "CVX": "Chevron", "KO": "Coca-Cola", "PEP": "PepsiCo", "BAC": "Bank of America",
    "COST": "Costco", "MCD": "McDonalds", "CSCO": "Cisco", "PFE": "Pfizer",
    "T": "AT&T", "VZ": "Verizon", "INTC": "Intel", "AMD": "AMD",
    "NFLX": "Netflix", "NKE": "Nike", "BA": "Boeing", "IBM": "IBM",
    "GE": "General Electric", "F": "Ford", "GM": "General Motors", "CAT": "Caterpillar",
    "GS": "Goldman Sachs", "MS": "Morgan Stanley", "C": "Citigroup", "AXP": "AmEx",
    "HON": "Honeywell", "MMM": "3M", "UNH": "UnitedHealth", "JNJ": "Johnson & Johnson",
    "WFC": "Wells Fargo", "ORCL": "Oracle", "CRM": "Salesforce", "ADBE": "Adobe", "QCOM": "Qualcomm"
}

with open(input_file, 'w') as f:
    json.dump(company_symbols_map, f)

symbols, names = np.array(list(company_symbols_map.items())).T
print(f"Список компаній: {len(symbols)} шт.")

start_date = "2020-01-01"
end_date = "2022-01-01"

print("Отримання даних...")

try:

    raw_data = yf.download(list(symbols), start=start_date, end=end_date, progress=True)

    if not raw_data.empty and 'Close' in raw_data.columns and 'Open' in raw_data.columns:
        close_prices = raw_data['Close']
        open_prices = raw_data['Open']
    else:
        raise Exception("Дані не завантажились або порожні")

except Exception as e:
    print(f"\nПомилка завантаження: {e}")
    close_prices, open_prices = generate_mock_data(company_symbols_map)


close_prices = close_prices.fillna(method='ffill').fillna(method='bfill')
open_prices = open_prices.fillna(method='ffill').fillna(method='bfill')


variation = close_prices - open_prices

available_symbols = variation.columns.tolist()
names = np.array([company_symbols_map.get(s, s) for s in available_symbols])

print(f"Використовується {len(available_symbols)} компаній для аналізу.")

X = variation.values.T
X /= X.std(axis=1)[:, np.newaxis] + 1e-8  # Нормалізація

print("Навчання моделі GraphicalLassoCV (пошук зв'язків)...")
edge_model = covariance.GraphicalLassoCV(cv=3)
edge_model.fit(X.T)

print("Виконання кластеризації (Affinity Propagation)...")
_, labels = cluster.affinity_propagation(edge_model.covariance_, random_state=0)
num_labels = labels.max()

print("\n" + "=" * 50)
print("ГРУПИ КОМПАНІЙ (КЛАСТЕРИ)")
print("=" * 50)

for i in range(num_labels + 1):
    cluster_names = names[labels == i]
    print(f"Кластер {i + 1}: {', '.join(cluster_names)}")
    print("-" * 50)

plt.figure(figsize=(10, 8))
plt.imshow(edge_model.covariance_, cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.title('Матриця коваріації (Сила зв\'язку між компаніями)')
plt.xlabel('Компанії')
plt.ylabel('Компанії')
plt.show()