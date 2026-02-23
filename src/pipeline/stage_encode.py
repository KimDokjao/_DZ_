import pandas as pd
import numpy as np
from .base import Handler
from utils.parsers import is_it_developer, extract_level_keywords, classify_developer_level
from utils.helpers import find_column_name, ColumnNotFoundError

class EncodingHandler(Handler):
    """
    Обработчик для фильтрации IT-разработчиков, определения уровня специалиста
    и формирования финальных массивов NumPy (X и y).
    """
    LEVEL_MAPPING = {'junior': 0, 'middle': 1, 'senior': 2}

    def handle(self, df: pd.DataFrame) -> dict:
        """
        Фильтрует IT-разработчиков, определяет их уровень и формирует X, y.
        """
        required_cols = ['ЗП', 'exp_total', 'position_name']
        for col in required_cols:
            if col not in df.columns:
                raise ColumnNotFoundError(f"[{self.__class__.__name__}] Ошибка: Ожидаемая колонка '{col}' отсутствует в DataFrame. Проверьте предыдущие стадии пайплайна.")

        it_mask = df['position_name'].apply(is_it_developer)
        df_it = df[it_mask].copy()
        print(f"[{self.__class__.__name__}] Отфильтровано IT-разработчиков: {df_it.shape[0]}")

        if df_it.shape[0] == 0:
            raise ValueError("Не найдено ни одного IT-разработчика после фильтрации.")

        level_keywords = df_it['position_name'].apply(extract_level_keywords)
        df_it['level'] = df_it.apply(
            lambda row: classify_developer_level(row['exp_total'], level_keywords[row.name]),
            axis=1
        )

        df_it.dropna(subset=['level'], inplace=True)
        if df_it.shape[0] == 0:
            raise ValueError("Не удалось определить уровень специалиста ни для одного IT-разработчика.")

        y_data = df_it['level'].map(self.LEVEL_MAPPING).values.astype(np.int32)

        cols_to_drop = ['city_name', 'position_name', 'level']
        col_salary = find_column_name(df_it, ['ЗП'])
        if col_salary in cols_to_drop:
            cols_to_drop.remove(col_salary)

        x_df = df_it.drop(columns=cols_to_drop, errors='ignore')
        x_data = x_df.apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)

        print(f"[{self.__class__.__name__}] Сформированы X ({x_data.shape}) и y ({y_data.shape}).")

        return super().handle({'x': x_data, 'y': y_data})