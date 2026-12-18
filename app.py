import json
import pickle
import cv2
import numpy as np
import pandas as pd
import PIL.Image
import PIL.ImageOps
import streamlit as st
from sklearn.neighbors import NearestNeighbors

from bovw import image_to_bovw_vector

MODEL_PATH = "models/kmeans.pkl"
CSV_PATH = "models/database.csv"

st.set_page_config(page_title="Поиск похожих изображений", layout="wide")

@st.cache_resource
def load_resources():
    with open(MODEL_PATH, "rb") as f:
        kmeans = pickle.load(f)

    df = pd.read_csv(CSV_PATH)
    vectors = np.array([json.loads(v) for v in df["vector"]], dtype=np.float32)

    nn_model = NearestNeighbors(metric="cosine", algorithm="brute")
    nn_model.fit(vectors)

    return kmeans, df, nn_model

def main():
    st.title("Система поиска похожих изображений (SIFT + BoVW)")
    st.write("Загрузите изображение, чтобы найти K наиболее похожих картинок в базе.")

    try:
        kmeans, df, nn_model = load_resources()
    except FileNotFoundError:
        st.error("Файлы моделей не найдены! Сначала запустите `train_kmeans.py` и `index_database.py`.")
        return

    k = st.sidebar.slider("Количество похожих изображений (K)", min_value=1, max_value=20, value=6)
    st.sidebar.info(f"Изображений в базе: {len(df)}\n\nКластеров K-Means: {kmeans.n_clusters}")

    uploaded_file = st.file_uploader(
        "Выберите изображение...",
        type=["png", "jpg", "jpeg", "webp", "tiff"]
    )

    if uploaded_file is not None:
        pil_image = PIL.Image.open(uploaded_file).convert("RGB")
        pil_image = PIL.ImageOps.exif_transpose(pil_image)

        col_query, _ = st.columns([1, 2])
        with col_query:
            st.subheader("Ваш запрос:")
            st.image(pil_image, use_container_width=True)

        img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        query_vector = image_to_bovw_vector(img_bgr, kmeans).reshape(1, -1)

        distances, indices = nn_model.kneighbors(query_vector, n_neighbors=k)

        st.subheader(f"Топ-{k} похожих изображений:")
        cols = st.columns(3) 

        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            row = df.iloc[idx]
            img_path = row["image_path"]
            similarity = 1.0 - dist 

            with cols[i % 3]:
                try:
                    res_img = PIL.Image.open(img_path).convert("RGB")
                    st.image(res_img, caption=f"#{i+1} | Сходство: {similarity:.3f} | ID: {row['id']}", use_container_width=True)
                except Exception as e:
                    st.warning(f"Не удалось открыть {img_path}: {e}")

if __name__ == "__main__":
    main()