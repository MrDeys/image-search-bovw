import os
import pickle
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

from bovw import get_image_paths, extract_sift_descriptors

TRAIN_DIR = "data/train"
MODEL_PATH = "models/kmeans.pkl"
N_CLUSTERS = 512          
MAX_DESCRIPTORS = 200_000 

def main():
    image_paths = get_image_paths(TRAIN_DIR)
    print(f"Найдено изображений для обучения: {len(image_paths)}")

    all_descriptors = []
    for path in tqdm(image_paths):
        img = cv2.imread(path)
        if img is None:
            continue
        desc = extract_sift_descriptors(img)
        if desc is not None:
            all_descriptors.append(desc)

    descriptors_matrix = np.vstack(all_descriptors).astype(np.float32)
    print(f"Всего извлечено дескрипторов: {len(descriptors_matrix)}")

    if len(descriptors_matrix) > MAX_DESCRIPTORS:
        rng = np.random.default_rng(seed=9)
        indices = rng.choice(len(descriptors_matrix), size=MAX_DESCRIPTORS, replace=False)
        descriptors_matrix = descriptors_matrix[indices]
        print(f"Выбрано случайным образом: {len(descriptors_matrix)}")

    kmeans = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=4096,
        random_state=9,
        n_init=3,
        verbose=1
    )
    kmeans.fit(descriptors_matrix)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(kmeans, f)

    print(f"Модель успешно сохранена!")

if __name__ == "__main__":
    main()