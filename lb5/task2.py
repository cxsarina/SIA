import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay


input_file = 'data_imbalance.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]


class_0 = np.array(X[y==0])
class_1 = np.array(X[y==1])


plt.figure()
plt.scatter(class_0[:, 0], class_0[:, 1], s=75, facecolors='black', edgecolors='black', linewidth=1, marker='x', label='Class 0')
plt.scatter(class_1[:, 0], class_1[:, 1], s=75, facecolors='white', edgecolors='black', linewidth=1, marker='o', label='Class 1')
plt.title('Вхідні дані (дисбаланс)')
plt.legend()
plt.show()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)


params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}


print("\n--- Training WITHOUT balance ---")
classifier = ExtraTreesClassifier(**params)
classifier.fit(X_train, y_train)
y_test_pred = classifier.predict(X_test)

print(classification_report(y_test, y_test_pred, target_names=['Class-0', 'Class-1']))


plt.figure(figsize=(6, 5))
ConfusionMatrixDisplay.from_estimator(classifier, X_test, y_test, cmap=plt.cm.Blues)
plt.title("Матриця невідповідностей (без балансування)")
plt.show()


print("\n--- Training WITH balance ---")
params['class_weight'] = 'balanced'
classifier_balanced = ExtraTreesClassifier(**params)
classifier_balanced.fit(X_train, y_train)
y_test_pred_balanced = classifier_balanced.predict(X_test)

print(classification_report(y_test, y_test_pred_balanced, target_names=['Class-0', 'Class-1']))


plt.figure(figsize=(6, 5))
ConfusionMatrixDisplay.from_estimator(classifier_balanced, X_test, y_test, cmap=plt.cm.Greens)
plt.title("Матриця невідповідностей (з балансуванням)")
plt.show()