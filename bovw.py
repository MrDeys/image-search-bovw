import cv2
import numpy as np
from pathlib import Path

sift = cv2.SIFT_create()

def get_image_paths(folder_path: str) -> list[str]:
    extensions = {".jpg", ".jpeg", ".png"}
    folder = Path(folder_path)
    return [
        str(p) for p in folder.rglob("*")
        if p.suffix.lower() in extensions
    ]

def extract_sift_descriptors(image_bgr: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    max_side = 800
    h, w = gray.shape
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))

    _, descriptors = sift.detectAndCompute(gray, None)
    return descriptors

def image_to_bovw_vector(image_bgr: np.ndarray, kmeans_model) -> np.ndarray:
    n_clusters = kmeans_model.n_clusters
    descriptors = extract_sift_descriptors(image_bgr)

    if descriptors is None or len(descriptors) == 0:
        return np.zeros(n_clusters, dtype=np.float32)

    descriptors = descriptors.astype(np.float32)
    labels = kmeans_model.predict(descriptors)

    histogram = np.bincount(labels, minlength=n_clusters).astype(np.float32)

    norm = np.linalg.norm(histogram)
    if norm > 0:
        histogram /= norm

    return histogram