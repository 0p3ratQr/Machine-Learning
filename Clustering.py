import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

df = pd.read_csv("WineQT.csv")  
X = df.drop(columns=["Id", "quality"])
feature_names = X.columns

print("Описание набора данных:")
print(df.describe())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o')
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.grid(True)
plt.show()

kmeans_4 = KMeans(n_clusters=4, random_state=42)
kmeans_labels_4 = kmeans_4.fit_predict(X_scaled)
kmeans_silhouette_4 = silhouette_score(X_scaled, kmeans_labels_4) if len(set(kmeans_labels_4)) > 1 else -1
print(f"K-Means Silhouette Score (k=4): {kmeans_silhouette_4}")

kmeans_2 = KMeans(n_clusters=2, random_state=42)
kmeans_labels_2 = kmeans_2.fit_predict(X_scaled)
kmeans_silhouette_2 = silhouette_score(X_scaled, kmeans_labels_2) if len(set(kmeans_labels_2)) > 1 else -1
print(f"K-Means Silhouette Score (k=2): {kmeans_silhouette_2}")

gmm_4 = GaussianMixture(n_components=4, random_state=42)
gmm_labels_4 = gmm_4.fit_predict(X_scaled)
gmm_silhouette_4 = silhouette_score(X_scaled, gmm_labels_4) if len(set(gmm_labels_4)) > 1 else -1
print(f"GMM Silhouette Score (k=4): {gmm_silhouette_4}")

gmm_2 = GaussianMixture(n_components=2, random_state=42)
gmm_labels_2 = gmm_2.fit_predict(X_scaled)
gmm_silhouette_2 = silhouette_score(X_scaled, gmm_labels_2) if len(set(gmm_labels_2)) > 1 else -1
print(f"GMM Silhouette Score (k=2): {gmm_silhouette_2}")

hierarchical_4 = AgglomerativeClustering(n_clusters=4)
hierarchical_labels_4 = hierarchical_4.fit_predict(X_scaled)
hierarchical_silhouette_4 = silhouette_score(X_scaled, hierarchical_labels_4) if len(set(hierarchical_labels_4)) > 1 else -1
print(f"Hierarchical Clustering Silhouette Score (k=4): {hierarchical_silhouette_4}")

hierarchical_2 = AgglomerativeClustering(n_clusters=2)
hierarchical_labels_2 = hierarchical_2.fit_predict(X_scaled)
hierarchical_silhouette_2 = silhouette_score(X_scaled, hierarchical_labels_2) if len(set(hierarchical_labels_2)) > 1 else -1
print(f"Hierarchical Clustering Silhouette Score (k=2): {hierarchical_silhouette_2}")

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels_4, cmap='viridis', alpha=0.5)
plt.title("K-Means (k=4)")

plt.subplot(2, 3, 2)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=gmm_labels_4, cmap='viridis', alpha=0.5)
plt.title("GMM (k=4)")

plt.subplot(2, 3, 3)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=hierarchical_labels_4, cmap='viridis', alpha=0.5)
plt.title("Hierarchical (k=4)")

plt.subplot(2, 3, 4)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels_2, cmap='viridis', alpha=0.5)
plt.title("K-Means (k=2)")

plt.subplot(2, 3, 5)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=gmm_labels_2, cmap='viridis', alpha=0.5)
plt.title("GMM (k=2)")

plt.subplot(2, 3, 6)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=hierarchical_labels_2, cmap='viridis', alpha=0.5)
plt.title("Hierarchical (k=2)")

plt.tight_layout()
plt.show()

np.random.seed(42)
small_sample_idx = np.random.choice(X_scaled.shape[0], size=int(X_scaled.shape[0] * 0.5), replace=False)
X_small = X_scaled[small_sample_idx]

kmeans_small_4 = KMeans(n_clusters=4, random_state=42).fit_predict(X_small)
kmeans_small_2 = KMeans(n_clusters=2, random_state=42).fit_predict(X_small)
gmm_small_4 = GaussianMixture(n_components=4, random_state=42).fit_predict(X_small)
gmm_small_2 = GaussianMixture(n_components=2, random_state=42).fit_predict(X_small)
hierarchical_small_4 = AgglomerativeClustering(n_clusters=4).fit_predict(X_small)
hierarchical_small_2 = AgglomerativeClustering(n_clusters=2).fit_predict(X_small)

print("\nРезультаты с уменьшенным набором данных (50% экземпляров):")
print(f"K-Means Silhouette (small, k=4): {silhouette_score(X_small, kmeans_small_4) if len(set(kmeans_small_4)) > 1 else -1}")
print(f"K-Means Silhouette (small, k=2): {silhouette_score(X_small, kmeans_small_2) if len(set(kmeans_small_2)) > 1 else -1}")
print(f"GMM Silhouette (small, k=4): {silhouette_score(X_small, gmm_small_4) if len(set(gmm_small_4)) > 1 else -1}")
print(f"GMM Silhouette (small, k=2): {silhouette_score(X_small, gmm_small_2) if len(set(gmm_small_2)) > 1 else -1}")
print(f"Hierarchical Silhouette (small, k=4): {silhouette_score(X_small, hierarchical_small_4) if len(set(hierarchical_small_4)) > 1 else -1}")
print(f"Hierarchical Silhouette (small, k=2): {silhouette_score(X_small, hierarchical_small_2) if len(set(hierarchical_small_2)) > 1 else -1}")

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.scatter(X_small[:, 0], X_small[:, 1], c=kmeans_small_4, cmap='viridis', alpha=0.5)
plt.title("K-Means (k=4, 50% data)")

plt.subplot(2, 3, 2)
plt.scatter(X_small[:, 0], X_small[:, 1], c=gmm_small_4, cmap='viridis', alpha=0.5)
plt.title("GMM (k=4, 50% data)")

plt.subplot(2, 3, 3)
plt.scatter(X_small[:, 0], X_small[:, 1], c=hierarchical_small_4, cmap='viridis', alpha=0.5)
plt.title("Hierarchical (k=4, 50% data)")

plt.subplot(2, 3, 4)
plt.scatter(X_small[:, 0], X_small[:, 1], c=kmeans_small_2, cmap='viridis', alpha=0.5)
plt.title("K-Means (k=2, 50% data)")

plt.subplot(2, 3, 5)
plt.scatter(X_small[:, 0], X_small[:, 1], c=gmm_small_2, cmap='viridis', alpha=0.5)
plt.title("GMM (k=2, 50% data)")

plt.subplot(2, 3, 6)
plt.scatter(X_small[:, 0], X_small[:, 1], c=hierarchical_small_2, cmap='viridis', alpha=0.5)
plt.title("Hierarchical (k=2, 50% data)")

plt.tight_layout()
plt.show()

# Уменьшение признаков
X_reduced_features = X_scaled[:, :2]

kmeans_reduced_4 = KMeans(n_clusters=4, random_state=42).fit_predict(X_reduced_features)
kmeans_reduced_2 = KMeans(n_clusters=2, random_state=42).fit_predict(X_reduced_features)
gmm_reduced_4 = GaussianMixture(n_components=4, random_state=42).fit_predict(X_reduced_features)
gmm_reduced_2 = GaussianMixture(n_components=2, random_state=42).fit_predict(X_reduced_features)
hierarchical_reduced_4 = AgglomerativeClustering(n_clusters=4).fit_predict(X_reduced_features)
hierarchical_reduced_2 = AgglomerativeClustering(n_clusters=2).fit_predict(X_reduced_features)

print("\nРезультаты с уменьшенным набором признаков:")
print(f"K-Means Silhouette (reduced features, k=4): {silhouette_score(X_reduced_features, kmeans_reduced_4) if len(set(kmeans_reduced_4)) > 1 else -1}")
print(f"K-Means Silhouette (reduced features, k=2): {silhouette_score(X_reduced_features, kmeans_reduced_2) if len(set(kmeans_reduced_2)) > 1 else -1}")
print(f"GMM Silhouette (reduced features, k=4): {silhouette_score(X_reduced_features, gmm_reduced_4) if len(set(gmm_reduced_4)) > 1 else -1}")
print(f"GMM Silhouette (reduced features, k=2): {silhouette_score(X_reduced_features, gmm_reduced_2) if len(set(gmm_reduced_2)) > 1 else -1}")
print(f"Hierarchical Silhouette (reduced features, k=4): {silhouette_score(X_reduced_features, hierarchical_reduced_4) if len(set(hierarchical_reduced_4)) > 1 else -1}")
print(f"Hierarchical Silhouette (reduced features, k=2): {silhouette_score(X_reduced_features, hierarchical_reduced_2) if len(set(hierarchical_reduced_2)) > 1 else -1}")

# Визуализация
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.scatter(X_reduced_features[:, 0], X_reduced_features[:, 1], c=kmeans_reduced_4, cmap='viridis', alpha=0.5)
plt.title("K-Means (k=4, reduced features)")

plt.subplot(2, 3, 2)
plt.scatter(X_reduced_features[:, 0], X_reduced_features[:, 1], c=gmm_reduced_4, cmap='viridis', alpha=0.5)
plt.title("GMM (k=4, reduced features)")

plt.subplot(2, 3, 3)
plt.scatter(X_reduced_features[:, 0], X_reduced_features[:, 1], c=hierarchical_reduced_4, cmap='viridis', alpha=0.5)
plt.title("Hierarchical (k=4, reduced features)")

plt.subplot(2, 3, 4)
plt.scatter(X_reduced_features[:, 0], X_reduced_features[:, 1], c=kmeans_reduced_2, cmap='viridis', alpha=0.5)
plt.title("K-Means (k=2, reduced features)")

plt.subplot(2, 3, 5)
plt.scatter(X_reduced_features[:, 0], X_reduced_features[:, 1], c=gmm_reduced_2, cmap='viridis', alpha=0.5)
plt.title("GMM (k=2, reduced features)")

plt.subplot(2, 3, 6)
plt.scatter(X_reduced_features[:, 0], X_reduced_features[:, 1], c=hierarchical_reduced_2, cmap='viridis', alpha=0.5)
plt.title("Hierarchical (k=2, reduced features)")

plt.tight_layout()
plt.show()

