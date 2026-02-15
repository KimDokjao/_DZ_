import argparse
import os
import sys

from pipeline.base import Handler
from pipeline.stage_load import DataLoadHandler, DataCleanHandler
from pipeline.stage_features import FeatureExtractionHandler
from pipeline.stage_transform import FeatureTransformHandler
from pipeline.stage_encode import EncodingHandler
from pipeline.stage_export import SaveNumpyHandler
def parse_data_pipeline(csv_path: str) -> None:
    """
    Запускает пайплайн обработки CSV-файла для задачи классификации уровня IT-разработчика.
    """
    print(f"\n--- Запуск пайплайна парсинга данных для классификации из '{os.path.basename(csv_path)}' ---")

    if not os.path.exists(csv_path):
        print(f"Ошибка: CSV-файл '{csv_path}' не найден. Пожалуйста, укажите корректный путь.")
        sys.exit(1)

    loader = DataLoadHandler()
    cleaner = DataCleanHandler()
    features = FeatureExtractionHandler()
    transformer = FeatureTransformHandler()
    encoder = EncodingHandler()
    exporter = SaveNumpyHandler(os.path.abspath(csv_path))

    loader.set_next(cleaner).set_next(features).set_next(transformer).set_next(encoder).set_next(exporter)

    try:
        status_message = loader.handle(csv_path)
        print(status_message)
    except Exception as e:
        print(f"Критическая ошибка в пайплайне: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HH Developer Level Predictor: Обработка CSV в .npy для классификации."
    )
    parser.add_argument(
        "csv_path",
        help="Путь к исходному CSV-файлу резюме HeadHunter (например, 'data/hh.csv')."
    )
    args = parser.parse_args()
    parse_data_pipeline(args.csv_path)