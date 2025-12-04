import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os


input_file = "data_regr_4.txt"

if not os.path.exists(input_file):
    raise FileNotFoundError(f"Файл не знайдено: {input_file}")

data = np.loadtxt(input_file, delimiter=',')
X = data[:, 0:1]
y = data[:, 1]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='green', label='Реальні дані')
plt.plot(X, y_pred, color='black', linewidth=2, label='Лінійна регресія')
plt.title("Лінійна регресія (Варіант 4)")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"Середня абсолютна похибка (MAE): {mae:.4f}")
print(f"Середньоквадратична похибка (MSE): {mse:.4f}")
print(f"Коефіцієнт детермінації (R2): {r2:.4f}")

print(f"\nРівняння регресії: y = {model.coef_[0]:.4f} * x + ({model.intercept_:.4f})")