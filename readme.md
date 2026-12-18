Установите зависимости:
pip install -r requirements.txt

Обучение, индексация и запуск веб-интерфейса
    1. Обучить модель кластеризации K-Means:
    python train_kmeans.py
    2. Проиндексировать базу изображений:
    python index_database.py
    3. Запустить веб-приложение Streamlit:
    python -m streamlit run app.py