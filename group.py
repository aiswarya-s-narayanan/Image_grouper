import os
import torch
import shutil
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm    # <-- added

# Load CLIP
import clip
model, preprocess = clip.load("ViT-B/32")

# Folder with images
IMAGE_FOLDER = "images/"

# Read all image paths
image_paths = [
    os.path.join(IMAGE_FOLDER, f)
    for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

embeddings = []

print("Extracting features...")

# Add progress bar here
for path in tqdm(image_paths, desc="Processing images"):
    image = preprocess(Image.open(path)).unsqueeze(0)

    with torch.no_grad():
        emb = model.encode_image(image).cpu().numpy().flatten()

    embeddings.append(emb)

# K-Means: set number of groups
k = 18
kmeans = KMeans(n_clusters=k)
labels = kmeans.fit_predict(embeddings)

#Rename
# Create folders and move images
for cluster_id in range(k):
    os.makedirs(f"cluster_{cluster_id}", exist_ok=True)

for i, label in enumerate(labels):
    shutil.copy(image_paths[i], f"cluster_{label}/")

# print("Images copied. Now renaming...")

# Rename images inside each cluster folder
for cluster_id in range(k):
    cluster_folder = f"cluster_{cluster_id}"
    files = os.listdir(cluster_folder)

    files.sort()  # optional but recommended

    for idx, filename in enumerate(files, start=1):
        old_path = os.path.join(cluster_folder, filename)
        new_path = os.path.join(cluster_folder, f"img{idx}.jpeg")
        os.rename(old_path, new_path)

# print("Done! Images renamed inside each cluster.")