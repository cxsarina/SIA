import pandas as pd
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

data = [
    ["Sunny", "High", "Weak", "No"],
    ["Sunny", "High", "Strong", "No"],
    ["Overcast", "High", "Weak", "Yes"],
    ["Rain", "High", "Weak", "Yes"],
    ["Rain", "Normal", "Weak", "Yes"],
    ["Rain", "Normal", "Strong", "No"],
    ["Overcast", "Normal", "Strong", "Yes"],
    ["Sunny", "High", "Weak", "No"],
    ["Sunny", "Normal", "Weak", "Yes"],
    ["Rain", "Normal", "Weak", "Yes"],
    ["Sunny", "Normal", "Strong", "Yes"],
    ["Overcast", "High", "Strong", "Yes"],
    ["Overcast", "Normal", "Weak", "Yes"],
    ["Rain", "High", "Strong", "No"]
]

df = pd.DataFrame(data, columns=["Outlook", "Humidity", "Wind", "Play"])

X = df[["Outlook", "Humidity", "Wind"]]
y = df["Play"]


enc = OrdinalEncoder()
X_enc = enc.fit_transform(X)

clf = CategoricalNB()
clf.fit(X_enc, y)


variant_14 = [["Sunny", "Normal", "Strong"]]

variant_14_enc = enc.transform(variant_14)

prediction = clf.predict(variant_14_enc)[0]
probabilities = clf.predict_proba(variant_14_enc)[0]

print("=== Результат для Варіанту 14 ===")
print(f"Умови: {variant_14[0]}")
print(f"Прогноз: {prediction}")
print(f"Ймовірності класів {clf.classes_}: {probabilities.round(3)}")

if prediction == "Yes":
    print("Висновок: Гра відбудеться.")
else:
    print("Висновок: Гра НЕ відбудеться.")