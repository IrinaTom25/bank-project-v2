import numpy as np
import pandas as pd
from collections import Counter

# ==========================================
# 3.5. СВОЯ РЕАЛИЗАЦИЯ АЛГОРИТМА (k-NN ДЛЯ АНОМАЛИЙ)
# ==========================================
print("\n=== ЗАДАНИЕ 3.5 (Своя реализация) ===")

def my_anomaly_detection(data, k=5, threshold_percentile=95):
    """
    Находит аномалии в данных на основе расстояния до k-ближайших соседей.
    
    Параметры:
    - data: массив numpy (признаки для поиска аномалий)
    - k: количество соседей для рассмотрения
    - threshold_percentile: процент отсечения для определения аномалий
    
    Возвращает:
    - массив с метками аномалий (1 - аномалия, 0 - норма)
    """
    n_samples = data.shape[0]
    anomaly_scores = np.zeros(n_samples)
    
    # Вычисляем евклидово расстояние между всеми точками
    for i in range(n_samples):
        # Вектор расстояний от точки i до всех остальных
        distances = np.sqrt(np.sum((data - data[i])**2, axis=1))
        
        # Сортируем расстояния и берем k-го соседа (исключаем саму точку)
        sorted_distances = np.sort(distances)
        # Расстояние до k-го соседа (индекс k, т.к. 0-й элемент - это сама точка)
        kth_distance = sorted_distances[k] if len(sorted_distances) > k else sorted_distances[-1]
        anomaly_scores[i] = kth_distance
    
    # Определяем порог для аномалий
    threshold = np.percentile(anomaly_scores, threshold_percentile)
    anomalies = (anomaly_scores > threshold).astype(int)
    
    return anomalies, anomaly_scores

# Пример применения для поиска аномальных транзакций
# Выбираем числовые признаки для анализа (например, сумму и тип транзакции)
# Для примера возьмем сумму и закодируем тип транзакции
sample_data = transactions[['amount']].values[:1000]  # Берем первые 1000 для примера
# В реальности нужно добавить больше признаков и нормализовать их

# Нормализация данных (важно для k-NN)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
sample_data_scaled = scaler.fit_transform(sample_data)

# Запускаем наш алгоритм
anomaly_labels, scores = my_anomaly_detection(sample_data_scaled, k=5, threshold_percentile=95)

print(f"Найдено аномалий: {np.sum(anomaly_labels)} из {len(anomaly_labels)}")
print("✅ Аномалии найдены с помощью СВОЕЙ реализации алгоритма!")