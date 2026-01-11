# k mean clustering
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler 

# Load features
features = np.load("features.npy")

#  Standardize features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)


#  Load and scale features
features = np.load("features.npy")
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Find best K using Silhouette Score
best_k, best_score = 2, -1
print("Evaluating K from 2 to 7...")
for k in range(2, 8):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(features_scaled)
    score = silhouette_score(features_scaled, labels)
    print(f"K={k}: Silhouette = {score:.4f}")
    if score > best_score:
        best_score, best_k = score, k

print(f"\n Best K = {best_k} (Silhouette Score = {best_score:.4f})")

# Run final clustering with best K
final_kmeans = KMeans(n_clusters=best_k, random_state=42)
final_labels = final_kmeans.fit_predict(features_scaled)

# Save
np.save("cluster_labels.npy", final_labels)

# Final evaluation
final_sil = silhouette_score(features_scaled, final_labels)
final_db = davies_bouldin_score(features_scaled, final_labels)
print("\n Final Clustering Results:")
print("Silhouette Score:", final_sil)
print("Davies-Bouldin Index:", final_db)