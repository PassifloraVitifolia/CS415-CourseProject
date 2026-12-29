"""Finds test and validation images that show the same ground as a training or scene-only image.

AID and UC Merced were cut from large aerial images, so two different files can show the same place. Images of the
same scene are compared with ORB keypoints; a pair is kept if at least 12 matched keypoints agree on one shift,
rotation and scale. Flat images (water, desert) have few keypoints, so some overlaps can be missed.
Writes results/overlaps_aid.csv and results/overlaps_ucm.csv. Needs opencv-python-headless.
"""

from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MIN_MATCHES = 12
FOLDERS = {"aid": Path("data/processed"), "ucm": Path("data/ucm")}


def keypoints(image):
    gray = cv2.resize(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY), (448, 448))
    points, descriptors = cv2.ORB_create(500, fastThreshold=7).detectAndCompute(gray, None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def agreeing_matches(a, b):
    """Number of keypoint matches that agree on one similarity transform between two images."""
    if min(len(a[0]), len(b[0])) < 20:
        return 0
    pairs = [m for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a[1], b[1], k=2) if len(m) == 2]
    good = [m for m, second in pairs if m.distance < 50 and m.distance < 0.75 * second.distance]
    if len(good) < MIN_MATCHES:
        return 0
    transform, agree = cv2.estimateAffinePartial2D(a[0][[m.queryIdx for m in good]], b[0][[m.trainIdx for m in good]],
                                                   ransacReprojThreshold=4)
    if transform is None or not 0.2 < np.hypot(transform[0, 0], transform[1, 0]) < 5:
        return 0
    return int(agree.sum())


def compare_scene(job):
    folder, scene = job
    meta = pd.read_csv(folder / "metadata.csv")
    images = np.load(folder / "images_224.npy", mmap_mode="r")
    split = meta["split"].to_numpy()
    index = np.where(meta["scene"] == scene)[0]
    points = {i: keypoints(images[i]) for i in index}
    held_out = [i for i in index if split[i] in ("test", "val")]
    used = [i for i in index if split[i] in ("train", "extra")]
    rows = []
    for i in held_out:
        for j in used:
            matches = agreeing_matches(points[i], points[j])
            if matches >= MIN_MATCHES:
                rows.append({"scene": scene, "image": i, "split": split[i], "other_image": j,
                             "other_split": split[j], "matches": matches})
    return rows


if __name__ == "__main__":
    for name, folder in FOLDERS.items():
        scenes = sorted(pd.read_csv(folder / "metadata.csv")["scene"].unique())
        with Pool() as pool:
            rows = sum(pool.map(compare_scene, [(folder, s) for s in scenes], chunksize=1), [])
        table = pd.DataFrame(rows).sort_values("matches", ascending=False)
        table.to_csv(f"results/overlaps_{name}.csv", index=False)
        print(name, table.drop_duplicates("image")["split"].value_counts().to_dict())
