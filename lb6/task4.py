import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


url = "https://raw.githubusercontent.com/susanli2016/Machine-Learning-with-Python/master/data/renfe_small.csv"
print("Завантаження даних...")
renfe = pd.read_csv(url)


target = "train_class"
features = ["origin", "destination", "train_type", "price"]

df = renfe.dropna(subset=[target] + features).copy()

df["price_bin"] = pd.qcut(df["price"], q=4, duplicates="drop")

X = df[["origin", "destination", "train_type", "price_bin"]]
y = df[target]

print(f"Розмір вибірки після очищення: {df.shape}")


column_transformer = ColumnTransformer([
    ("onehot", OneHotEncoder(handle_unknown="ignore"),
     ["origin", "destination", "train_type", "price_bin"])
])

pipeline = Pipeline([
    ("preprocessing", column_transformer),
    ("classifier", MultinomialNB())
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print("Навчання моделі...")
pipeline.fit(X_train, y_train)

print("Оцінка результатів...")
y_pred = pipeline.predict(X_test)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, zero_division=0))

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

plt.figure(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, xticks_rotation='vertical')
plt.title("Матриця плутанини (Renfe)")
plt.show()