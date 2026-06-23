import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# 3.5. СВОЯ РЕАЛИЗАЦИЯ ЛИНЕЙНОЙ РЕГРЕССИИ (ГРАДИЕНТНЫЙ СПУСК + РЕГУЛЯРИЗАЦИЯ)
# ==========================================
print("\n=== ЗАДАНИЕ 3.5 (Своя реализация линейной регрессии) ===")

class LinearRegressionSGD:
    """
    Линейная регрессия с градиентным спуском и регуляризацией
    """
    def __init__(self, learning_rate=0.01, n_iterations=1000, 
                 reg_type='l2', reg_lambda=0.01, batch_size=32, tol=1e-6):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.reg_type = reg_type  # 'l1', 'l2', 'elastic_net'
        self.reg_lambda = reg_lambda
        self.batch_size = batch_size
        self.tol = tol
        self.weights = None
        self.bias = None
        self.loss_history = []
        
    def _standardize(self, X, y=None):
        """Стандартизация признаков и целевой переменной"""
        self.scaler_X = StandardScaler()
        X_scaled = self.scaler_X.fit_transform(X)
        
        if y is not None:
            self.scaler_y = StandardScaler()
            y_scaled = self.scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()
            return X_scaled, y_scaled
        return X_scaled
    
    def _compute_loss(self, X, y):
        """Вычисление MSE с регуляризацией"""
        n_samples = X.shape[0]
        predictions = X.dot(self.weights) + self.bias
        mse = np.mean((predictions - y) ** 2)
        
        # Регуляризация
        if self.reg_type == 'l2':
            reg = self.reg_lambda * np.sum(self.weights ** 2)
        elif self.reg_type == 'l1':
            reg = self.reg_lambda * np.sum(np.abs(self.weights))
        elif self.reg_type == 'elastic_net':
            reg = self.reg_lambda * (0.5 * np.sum(self.weights ** 2) + 0.5 * np.sum(np.abs(self.weights)))
        else:
            reg = 0
            
        return mse + reg
    
    def _compute_gradients(self, X_batch, y_batch):
        """Вычисление градиентов с регуляризацией"""
        n_batch = X_batch.shape[0]
        predictions = X_batch.dot(self.weights) + self.bias
        errors = predictions - y_batch
        
        # Градиент по весам (MSE)
        grad_weights = (2 / n_batch) * X_batch.T.dot(errors)
        
        # Добавляем градиент регуляризации
        if self.reg_type == 'l2':
            grad_weights += 2 * self.reg_lambda * self.weights
        elif self.reg_type == 'l1':
            grad_weights += self.reg_lambda * np.sign(self.weights)
        elif self.reg_type == 'elastic_net':
            grad_weights += self.reg_lambda * (self.weights + np.sign(self.weights))
        
        # Градиент по свободному члену
        grad_bias = (2 / n_batch) * np.sum(errors)
        
        return grad_weights, grad_bias
    
    def fit(self, X, y):
        """Обучение модели с помощью mini-batch градиентного спуска"""
        # Стандартизация данных
        X_scaled, y_scaled = self._standardize(X, y)
        
        n_samples, n_features = X_scaled.shape
        
        # Инициализация весов
        np.random.seed(42)
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0.0
        
        self.loss_history = []
        
        for iteration in range(self.n_iterations):
            # Перемешиваем данные
            indices = np.random.permutation(n_samples)
            X_shuffled = X_scaled[indices]
            y_shuffled = y_scaled[indices]
            
            # Mini-batch обучение
            for i in range(0, n_samples, self.batch_size):
                X_batch = X_shuffled[i:i+self.batch_size]
                y_batch = y_shuffled[i:i+self.batch_size]
                
                # Вычисляем градиенты
                grad_weights, grad_bias = self._compute_gradients(X_batch, y_batch)
                
                # Обновляем веса
                self.weights -= self.learning_rate * grad_weights
                self.bias -= self.learning_rate * grad_bias
            
            # Вычисляем полную функцию потерь
            loss = self._compute_loss(X_scaled, y_scaled)
            self.loss_history.append(loss)
            
            # Проверка на сходимость (ранняя остановка)
            if iteration > 0 and abs(self.loss_history[-1] - self.loss_history[-2]) < self.tol:
                print(f"   Ранняя остановка на итерации {iteration}")
                break
            
            # Вывод прогресса
            if (iteration + 1) % 100 == 0:
                print(f"   Итерация {iteration+1}/{self.n_iterations}, Loss: {loss:.4f}")
        
        print(f"   Обучение завершено за {len(self.loss_history)} итераций")
        return self
    
    def predict(self, X):
        """Предсказание"""
        X_scaled = self.scaler_X.transform(X)
        predictions = X_scaled.dot(self.weights) + self.bias
        return self.scaler_y.inverse_transform(predictions.reshape(-1, 1)).flatten()
    
    def get_feature_importance(self, feature_names):
        """Важность признаков (модуль веса)"""
        importance = pd.DataFrame({
            'Название признака': feature_names,
            'Важность признака': np.abs(self.weights)
        })
        return importance.sort_values('Важность признака', ascending=False)

# ==========================================
# ИСПОЛЬЗОВАНИЕ МОДЕЛИ
# ==========================================

# Подготовка данных (используем уже загруженные training_points и training_values)
print("\n📊 Подготовка данных...")

# Берём только числовые признаки (исключаем 'Год реновации' как неинформативный)
feature_names = [col for col in training_points.columns if col != 'Год реновации']
X_train = training_points[feature_names].values
y_train = training_values.values

print(f"   Признаков: {len(feature_names)}, объектов: {len(X_train)}")

# ==========================================
# ОБУЧЕНИЕ МОЕЙ МОДЕЛИ
# ==========================================
print("\n🚀 Обучение своей модели (SGD + L2 регуляризация)...")

my_model = LinearRegressionSGD(
    learning_rate=0.01,
    n_iterations=1000,
    reg_type='l2',
    reg_lambda=0.01,
    batch_size=64
)

my_model.fit(X_train, y_train)

# ==========================================
# ПРЕДСКАЗАНИЕ НА ТЕСТОВЫХ ДАННЫХ
# ==========================================
print("\n📊 Предсказание на тестовых данных...")

# Подготовка тестовых данных
X_test = test_points[feature_names].values
y_test = test_values.values

# Предсказания моей модели
my_predictions = my_model.predict(X_test)

# ==========================================
# СРАВНЕНИЕ С ГОТОВОЙ МОДЕЛЬЮ
# ==========================================
print("\n📊 Сравнение моделей:")

# Готовая модель из sklearn
from sklearn.linear_model import Ridge
sklearn_model = Ridge(alpha=0.01)
sklearn_model.fit(X_train, y_train)
sklearn_predictions = sklearn_model.predict(X_test)

# Метрики
my_mae = mean_absolute_error(y_test, my_predictions)
my_rmse = np.sqrt(mean_squared_error(y_test, my_predictions))
sklearn_mae = mean_absolute_error(y_test, sklearn_predictions)
sklearn_rmse = np.sqrt(mean_squared_error(y_test, sklearn_predictions))

print(f"\n   {'Модель':<20} {'MAE':<15} {'RMSE':<15}")
print(f"   {'-'*50}")
print(f"   {'Моя модель (SGD+L2)':<20} {my_mae:<15.2f} {my_rmse:<15.2f}")
print(f"   {'Sklearn (Ridge)':<20} {sklearn_mae:<15.2f} {sklearn_rmse:<15.2f}")

# ==========================================
# ВАЖНОСТЬ ПРИЗНАКОВ
# ==========================================
print("\n📊 Важность признаков (моя модель):")
importance = my_model.get_feature_importance(feature_names)
print(importance.head(10))

# ==========================================
# ГРАФИК ОБУЧЕНИЯ (функция потерь)
# ==========================================
print("\n📈 График обучения (функция потерь)...")

plt.figure(figsize=(10, 5))
plt.plot(range(len(my_model.loss_history)), my_model.loss_history)
plt.xlabel('Итерация')
plt.ylabel('Loss')
plt.title('Функция потерь при обучении SGD')
plt.grid(True, alpha=0.3)
plt.savefig('sgd_training_loss.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ График сохранён как 'sgd_training_loss.png'")