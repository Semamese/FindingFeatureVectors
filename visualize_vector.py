import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np

# Load vector
vector_path = "vectors/woman_vector.pt"
concept_vector = torch.load(vector_path)  # Shape: [1, 1280, 8, 8]

# Flatten to 1D for analysis (81,920 elements) - Detach to allow numpy()
flat_vector = concept_vector.detach().view(-1).cpu().numpy()  # Detach here

# 1. Compute and print norm (overall strength)
norm = np.linalg.norm(flat_vector)
print(f"Vector L2 Norm: {norm:.4f}")
with open("norm.txt", "w") as f:
    f.write(f"{norm:.4f}\n")  # Save for reference

# 2. Histogram: Distribution of elements (check if zero-centered/random or structured)
plt.figure(figsize=(8, 4))
plt.hist(flat_vector, bins=100, color='blue', alpha=0.7)
plt.title("Histogram of Vector Elements")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.grid(True)
plt.savefig("hist.png")
plt.close()

# 3. PCA: Project channels/spatial to 2D (check alignment/clusters)
# Reshape to [1280, 64] (channels x flattened spatial 8x8)
reshaped = concept_vector.detach().squeeze(0).view(1280, -1).cpu().numpy()  # Detach here too

pca = PCA(n_components=2)
pca_result = pca.fit_transform(reshaped)  # Project channels to 2D

plt.figure(figsize=(8, 6))
plt.scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.5)
plt.title("PCA Projection of Vector Channels")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid(True)
plt.savefig("pca.png")
plt.close()

print("Visualizations saved: norm.txt, hist.png, pca.png")