import numpy as np
from sklearn.decomposition import PCA

# Load data
features = np.load("features.npy")
labels = np.load("cluster_labels.npy")

# Apply PCA
pca = PCA(n_components=2, random_state=42)
features_2d = pca.fit_transform(features)

# Save results
np.save("features_2d.npy", features_2d)

print("PCA completed")
print("Explained variance ratio:", pca.explained_variance_ratio_)
