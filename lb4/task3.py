import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt  # <--- Додана бібліотека для графіків
import os

input_file = "data_multivar_regr.txt"


if not os.path.exists(input_file):
    print(f"Увага: Файл {input_file} не знайдено. Генерую випадкові дані для демонстрації.")
    X = np.random.rand(100, 3) * 10
    # y = 2*x1 + 4*x2 - 1.8*x3 + noise
    y = 2*X[:, 0] + 4*X[:, 1] - 1.8*X[:, 2] + np.random.randn(100) * 0.5
else:
    data = np.loadtxt(input_file, delimiter=',')
    X = data[:, :-1]
    y = data[:, -1]

num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]


linear_regressor = linear_model.LinearRegression()
linear_regressor.fit(X_train, y_train)

y_test_pred = linear_regressor.predict(X_test)
print("=== Linear Regressor performance ===")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred), 2))

polynomial = PolynomialFeatures(degree=10)
X_train_transformed = polynomial.fit_transform(X_train)

poly_linear_model = linear_model.LinearRegression()
poly_linear_model.fit(X_train_transformed, y_train)


datapoint = [[7.75, 6.35, 5.56]]
poly_datapoint = polynomial.fit_transform(datapoint)

print("\n=== Prediction for datapoint [7.75, 6.35, 5.56] ===")
print("Linear regression:", linear_regressor.predict(datapoint)[0])
print("Polynomial regression:", poly_linear_model.predict(poly_datapoint)[0])


coeffs = linear_regressor.coef_


feature_names = [f'x{i+1}' for i in range(len(coeffs))]


plt.figure(figsize=(8, 5))
plt.bar(feature_names, coeffs, color='#46999a')

plt.title('Вплив ознак на результат (коефіцієнти моделі)')
plt.xlabel('Ознака')
plt.ylabel('Коефіцієнт')


plt.grid(axis='both', linestyle='-', alpha=0.3)
plt.axhline(0, color='grey', linewidth=0.8)

plt.show()