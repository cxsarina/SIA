import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
import sklearn.metrics as sm
import pickle
import os

input_file = "data_singlevar_regr.txt"

if not os.path.exists(input_file):
    raise FileNotFoundError(f"Файл не знайдено: {input_file}")

data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]


num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)

y_test_pred = regressor.predict(X_test)

plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='green', label='Реальні дані')
plt.plot(X_test, y_test_pred, color='black', linewidth=4, label='Лінійна регресія')
plt.title("Лінійна регресія однієї змінної")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

print("Linear regressor performance:")
print("Середня абсолютна похибка (MAE) =", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("Середньоквадратична похибка (MSE) =", round(sm.mean_squared_error(y_test, y_test_pred), 2))
print("Медіанна абсолютна похибка =", round(sm.median_absolute_error(y_test, y_test_pred), 2))
print("Пояснена дисперсія =", round(sm.explained_variance_score(y_test, y_test_pred), 2))
print("Коефіцієнт детермінації (R2) =", round(sm.r2_score(y_test, y_test_pred), 2))

with open("model.pkl", "wb") as f:
    pickle.dump(regressor, f)

with open("model.pkl", "rb") as f:
    regressor_model = pickle.load(f)

y_test_pred_new = regressor_model.predict(X_test)
print("\nNew mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred_new), 2))