import pandas as pd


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

print("=== Частотні та ймовірнісні таблиці ===\n")

for col in ["Outlook", "Humidity", "Wind"]:
    print(f"--- Аналіз ознаки: {col} ---")

    crosstab = pd.crosstab(df[col], df["Play"])
    print("Частотна таблиця:")
    print(crosstab)
    print()


    likelihood = pd.DataFrame({
        "P(Value|Yes)": (crosstab["Yes"] / crosstab["Yes"].sum()).round(2),
        "P(Value|No)": (crosstab["No"] / crosstab["No"].sum()).round(2)
    })

    print(f"Таблиця ймовірностей P({col} | Play):")
    print(likelihood)
    print("-" * 40 + "\n")

p_yes = (df["Play"] == "Yes").mean()
p_no = 1 - p_yes
print(f"=== Апріорні ймовірності ===\nP(Yes) = {p_yes:.2f}\nP(No) = {p_no:.2f}")