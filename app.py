import streamlit as st
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# Load data
features = np.load("features.npy")
image_paths = np.load("image_paths.npy")
labels = np.load("cluster_labels.npy")

# Load model
device = torch.device("cpu")
model = models.efficientnet_b0(pretrained=True)
model.classifier = torch.nn.Identity()
model.eval()
model.to(device)

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def extract_feature(img):
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model(img)
    return feat.squeeze().numpy()

# UI
st.title("🛰️ Satellite Image Clustering & Retrieval System")

features_2d = np.load("features_2d.npy")
labels = np.load("cluster_labels.npy")

image_paths = np.load("image_paths.npy", allow_pickle=True)

st.subheader("📊 Cluster Visualization (PCA Projection)")

fig, ax = plt.subplots()
scatter = ax.scatter(
    features_2d[:, 0],
    features_2d[:, 1],
    c=labels,
    cmap="tab10",
    s=5
)
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")
st.pyplot(fig)

st.subheader("📈 Cluster Statistics")

cluster_sizes = {
    int(c): int(sum(labels == c))
    for c in set(labels)
}

st.json(cluster_sizes)

uploaded_file = st.file_uploader("Upload a satellite image", type=["jpg", "png", "jpeg", "tif"])

top_k = st.slider("Number of similar images", 1, 10, 5)

if uploaded_file:
    query_img = Image.open(uploaded_file).convert("RGB")
    st.image(query_img, caption="Query Image", width=250)

    query_feat = extract_feature(query_img)

    # Similarity
    sims = cosine_similarity([query_feat], features)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]

    st.subheader("🔍 Retrieved Similar Images")

    cols = st.columns(top_k)
    for i, idx in enumerate(top_indices):
        img = Image.open(image_paths[idx])
        cols[i].image(img, caption=f"Cluster {labels[idx]}", width=150)
