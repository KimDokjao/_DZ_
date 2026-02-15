import os
import sys
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

DATA_DIR, RES_DIR = 'data', 'resources'
X_PATH, Y_PATH = os.path.join(DATA_DIR, 'x_data.npy'), os.path.join(DATA_DIR, 'y_data.npy')
MODEL_LR_PATH = os.path.join(RES_DIR, 'classifier_lr.pkl')
MODEL_RF_PATH = os.path.join(RES_DIR, 'classifier_rf.pkl')
BALANCE_PLOT_PATH = os.path.join(RES_DIR, 'class_balance.png')

LEVEL_MAP = {0: 'junior', 1: 'middle', 2: 'senior'}
def plot_balance(y: np.ndarray, save_path: str) -> None:
    """Строит и сохраняет график баланса классов."""
    counts = Counter(y)
    sorted_counts = sorted(counts.items(), key=lambda item: int(item[0]))
    labels = [LEVEL_MAP[int(c[0])] for c in sorted_counts]
    values = [c[1] for c in sorted_counts]
    total = sum(values)
    percentages = [f'{val / total:.1%}' for val in values]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=labels, y=values, palette='viridis')
    plt.title("Баланс классов IT-разработчиков")
    plt.xlabel("Уровень специалиста")
    plt.ylabel("Количество резюме")
    for i, count in enumerate(values):
        plt.text(i, count, f'{count}\n({percentages[i]})', ha='center', va='bottom')

    try:
        plt.savefig(save_path)
        print(f"График баланса классов сохранен в: {save_path}")
    except Exception as e:
        print(f"Ошибка при сохранении графика: {e}")
    plt.close()
def train_and_evaluate_model(model, X_train, X_test, y_train, y_test, model_name: str, model_save_path: str) -> str:
    """Обучает, оценивает и сохраняет модель."""
    print(f"\n--- Обучение модели: {model_name} ---")
    model.fit(X_train, y_train)
    print(f"Модель {model_name} обучена.")

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=list(LEVEL_MAP.values()))
    print(f"\n--- Отчет о классификации ({model_name}) ---\n{report}\n----------------------------------")

    joblib.dump(model, model_save_path)
    print(f"Модель {model_name} успешно сохранена в '{model_save_path}'.")
    return report
def train_classifier_pipeline() -> None:
    """
    Запускает пайплайн обучения моделей классификации (Logistic Regression, RandomForest).
    """
    print("\n--- Запуск пайплайна обучения моделей классификации ---")

    if not os.path.exists(X_PATH) or not os.path.exists(Y_PATH):
        print(f"Ошибка: Файлы '{X_PATH}' или '{Y_PATH}' не найдены.")
        print("Пожалуйста, сначала запустите 'parse_data.py', чтобы создать эти файлы.")
        sys.exit(1)

    try:
        X = np.load(X_PATH)
        y = np.load(Y_PATH)
        print(f"Загружены данные: X ({X.shape[0]}, {X.shape[1]}), y ({y.shape[0]}).")
    except Exception as e:
        print(f"Ошибка загрузки .npy файлов: {e}")
        sys.exit(1)

    unique_y = np.unique(y)
    print(f"Уникальные значения y: {unique_y}")
    expected_labels = set(LEVEL_MAP.keys())
    if not np.all(np.isin(unique_y, list(expected_labels))):
        print(f"Ошибка: Неожиданные значения в y: {unique_y}. Ожидались {list(expected_labels)}.")
        print("Убедитесь, что 'parse_data.py' был запущен корректно.")
        sys.exit(1)

    plot_balance(y, BALANCE_PLOT_PATH)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Данные разделены: Обучение {X_train.shape[0]}, Тест {X_test.shape[0]}.")

    lr_model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    report_lr = train_and_evaluate_model(lr_model, X_train, X_test, y_train, y_test, "LogisticRegression", MODEL_LR_PATH)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
    report_rf = train_and_evaluate_model(rf_model, X_train, X_test, y_train, y_test, "RandomForestClassifier", MODEL_RF_PATH)

    print("\n--- Сводный отчет по моделям ---")
    print(f"Logistic Regression:\n{report_lr}")
    print(f"\nRandomForestClassifier:\n{report_rf}")
    print("---------------------------------")

if __name__ == "__main__":
    train_classifier_pipeline()