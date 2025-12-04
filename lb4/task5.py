import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score



m = 100
X = np.linspace(-3, 3, m).reshape(-1, 1)
y = np.sin(X) + np.random.uniform(-0.5, 0.5, (m, 1))
y = y.flatten()


lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_lin_pred = lin_reg.predict(X)

poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)

poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_poly_pred = poly_reg.predict(X_poly)


poly_features_3 = PolynomialFeatures(degree=3, include_bias=False)
X_poly_3 = poly_features_3.fit_transform(X)
poly_reg_3 = LinearRegression()
poly_reg_3.fit(X_poly_3, y)
y_poly_pred_3 = poly_reg_3.predict(X_poly_3)


print("=== Лінійна регресія ===")
print(f"R2: {r2_score(y, y_lin_pred):.3f}")
print(f"MSE: {mean_squared_error(y, y_lin_pred):.3f}")

print("\n=== Поліноміальна регресія (ступінь 2) ===")
print(f"R2: {r2_score(y, y_poly_pred):.3f}")
print(f"MSE: {mean_squared_error(y, y_poly_pred):.3f}")

print("\n=== Поліноміальна регресія (ступінь 3) ===")
print(f"R2: {r2_score(y, y_poly_pred_3):.3f}")
print(f"MSE: {mean_squared_error(y, y_poly_pred_3):.3f}")


plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='blue', alpha=0.5, label='Дані (Варіант 9: sin(x))')
plt.plot(X, y_lin_pred, 'r--', label='Лінійна регресія')
plt.plot(X, y_poly_pred, 'g-', linewidth=2, label='Поліном (deg=2)')
plt.plot(X, y_poly_pred_3, 'orange', linewidth=2, label='Поліном (deg=3)')
plt.title("Варіант 9: y = sin(x) + noise")
plt.legend()
plt.grid(True)
plt.show()