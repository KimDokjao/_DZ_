import argparse
import os
import sys
import joblib
import numpy as np
from typing import List

MODEL_PATH = os.path.join('resources', 'classifier_rf.pkl')
LEVEL_MAP = {0: 'junior', 1: 'middle', 2: 'senior'}

def predict_level(npy_path: str) -> List[str]:
    """
    Загружает подготовленные признаки из .npy файла, применяет обученную модель
    Random Forest и возвращает список предсказанных уровней разработчиков.

    Args:
        npy_path: Путь к файлу x_data.npy с подготовленными признаками.

    Returns:
        Список предсказанных уровней разработчиков (List[str]).

    Raises:
        FileNotFoundError: Если файл признаков или модель не найдены.
        Exception: В случае других ошибок при загрузке или предсказании.
    """
    if not os.path.exists(npy_path):
        raise FileNotFoundError(f"Файл признаков '{npy_path}' не найден.")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Модель '{MODEL_PATH}' не найдена. Запустите train_classifier.py.")

    x_data = np.load(npy_path)
    model = joblib.load(MODEL_PATH)
    predictions_numeric = model.predict(x_data)

    return [LEVEL_MAP[int(p)] for p in predictions_numeric]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HH Developer Level Predictor: Предсказание уровня разработчика."
    )
    parser.add_argument(
        "npy_path",
        help="Путь к файлу x_data.npy с подготовленными признаками."
    )
    args = parser.parse_args()

    if not args.npy_path.endswith('.npy'):
        print(f"Ошибка: Ожидается файл .npy, получен '{args.npy_path}'.")
        sys.exit(1)

    try:
        results = predict_level(args.npy_path)
        print(f"\n--- Предсказанные уровни разработчиков ({len(results)} шт.) ---")
        # Выводим только первые 10 результатов для краткости
        print(results[:10], "..." if len(results) > 10 else "")
        print("----------------------------------------------------")
    except (FileNotFoundError, Exception) as e:
        print(f"Критическая ошибка: {e}")
        sys.exit(1)