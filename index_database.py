import json
import os
import pickle
import cv2
import pandas as pd
from tqdm import tqdm

from bovw import get_image_paths, image_to_bovw_vector

DB_DIR = "data/database"
MODEL_PATH = "models/kmeans.pkl"
CSV_PATH = "models/database.csv"

def main():
    with open(MODEL_PATH, "rb") as f:
        kmeans = pickle.load(f)

    image_paths = get_image_paths(DB_DIR)
    print(f"Найдено изображений в базе: {len(image_paths)}")

    records = []
    for idx, path in enumerate(tqdm(image_paths)):
        img = cv2.imread(path)
        if img is None:
            continue
        vector = image_to_bovw_vector(img, kmeans)

        records.append({
            "id": idx,
            "image_path": path,
            "vector": json.dumps(vector.tolist())
        })

    df = pd.DataFrame(records, columns=["id", "image_path", "vector"])
    df.to_csv(CSV_PATH, index=False)
    print(f"База успешно проиндексирована!")

if __name__ == "__main__":
    main()