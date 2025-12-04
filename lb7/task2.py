import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin

iris = load_iris()
X = iris['data']
y = iris['target']


kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10, max_iter=300, random_state=0)

kmeans.fit(X)

y_kmeans = kmeans.predict(X)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis')
plt.title('Sklearn KMeans Result')

centers = kmeans.cluster_centers_

plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, alpha=0.5)



def find_clusters(X, n_clusters, rseed=2):
    rng = np.random.RandomState(rseed)

    i = rng.permutation(X.shape[0])[:n_clusters]

    centers = X[i]

    while True:
        labels = pairwise_distances_argmin(X, centers)

        new_centers = np.array([X[labels == i].mean(0) for i in range(n_clusters)])

        if np.all(centers == new_centers):
            break

        centers = new_centers

    return centers, labels


centers_manual, labels_manual = find_clusters(X, 3)

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=labels_manual, s=50, cmap='viridis')
plt.scatter(centers_manual[:, 0], centers_manual[:, 1], c='black', s=200, alpha=0.5)
plt.title('Manual Implementation Result')

plt.show()