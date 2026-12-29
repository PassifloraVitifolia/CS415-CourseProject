"""Second dataset: UC Merced (2,100 images, 21 scenes) with the multi-label annotation of Chaudhuri et al. (2018).

Same steps as 01_data_preparation.ipynb: the multi-label release has no scene names, so every image is matched to
the original UC Merced images with 32 x 32 thumbnails. Then the images of every scene are split 72 / 8 / 20 % into
train / validation / test. Writes data/ucm/ in the format that aidml.load_data reads.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from PIL import Image

OUT_DIR = Path("data/ucm")
CACHE_DIR = "data/raw/hf_cache"
SPLIT_SEED = 0
IMAGE_SIZE = 224
THUMB_SIZE = 32


def resize(image):
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    thumb = image.convert("L").resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)
    return np.asarray(image), np.asarray(thumb, dtype=np.float32).ravel() / 255


def load_images(dataset):
    pairs = [resize(example["image"]) for example in dataset]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])


multilabel = load_dataset("jonathan-roberts1/UC_Merced_LandUse_MultiLabel", split="train", cache_dir=CACHE_DIR)
original = load_dataset("blanchon/UC_Merced", split="train", cache_dir=CACHE_DIR)
print(multilabel.features, original.features)
object_names = multilabel.features["label"].feature.names
scene_names = original.features["label"].names

ml_images, ml_thumbs = load_images(multilabel)
images, thumbs = load_images(original)
dist = (ml_thumbs**2).sum(1)[:, None] + (thumbs**2).sum(1)[None, :] - 2 * ml_thumbs @ thumbs.T
dist = np.sqrt(np.maximum(dist, 0))
nearest = np.argsort(dist, axis=1)[:, :2]
best = nearest[:, 0]
rows = np.arange(len(dist))
pixel_difference = np.abs(ml_images.astype(np.float32) - images[best]).mean(axis=(1, 2, 3))
matching = {
    "multilabel_images": len(best),
    "distinct_matches": int(len(np.unique(best))),
    "largest_match_distance": float(dist[rows, best].max()),
    "smallest_second_best_distance": float(dist[rows, nearest[:, 1]].min()),
    "largest_pixel_difference": float(pixel_difference.max()),
}
print(json.dumps(matching, indent=2))

# The images and labels of the multi-label release are used; the match only gives the scene.
labels = np.zeros((len(multilabel), len(object_names)), dtype=np.float32)
for i, present in enumerate(multilabel["label"]):
    labels[i, present] = 1
scenes = np.array(original["label"])[best]
meta = pd.DataFrame({"file": [f"multilabel_{i}" for i in rows], "scene": [scene_names[s] for s in scenes],
                     "scene_id": scenes, "split": "train"})
meta = pd.concat([meta, pd.DataFrame(labels, columns=object_names)], axis=1)
rng = np.random.default_rng(SPLIT_SEED)
for scene in np.unique(scenes):
    order = rng.permutation(np.where(scenes == scene)[0])
    n_test, n_val = round(0.20 * len(order)), round(0.08 * len(order))
    meta.loc[order[:n_test], "split"] = "test"
    meta.loc[order[n_test:n_test + n_val], "split"] = "val"

print(meta["split"].value_counts().to_string())
print("images per scene:", np.bincount(scenes).min(), "to", np.bincount(scenes).max())
print(meta.groupby("split")[object_names].sum().astype(int).T.to_string())

OUT_DIR.mkdir(parents=True, exist_ok=True)
np.save(OUT_DIR / "images_224.npy", ml_images)
meta.to_csv(OUT_DIR / "metadata.csv", index=False)
with open(OUT_DIR / "labels.json", "w") as f:
    json.dump({"objects": object_names, "scenes": scene_names}, f, indent=2)
with open("results/ucm_matching.json", "w") as f:
    json.dump(matching, f, indent=2)
