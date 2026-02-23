import pandas as pd
import numpy as np
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from .base import Handler
from utils.helpers import find_column_name, ColumnNotFoundError

class FeatureTransformHandler(Handler):
    """
    Обработчик для TF-IDF векторизации текстовых признаков и масштабирования числовых.
    Сохраняет веса векторизатора и скалера в папку resources.
    """
    RESOURCES_DIR = "resources"
    VECTORIZER_PATH = os.path.join(RESOURCES_DIR, "vectorizer.pkl")
    SCALER_PATH = os.path.join(RESOURCES_DIR, "scaler.pkl")

    def __init__(self):
        super().__init__()
        os.makedirs(self.RESOURCES_DIR, exist_ok=True)

    def _load_or_fit_vectorizer(self, text_data: pd.Series, is_training: bool) -> TfidfVectorizer:
        if os.path.exists(self.VECTORIZER_PATH) and not is_training:
            return joblib.load(self.VECTORIZER_PATH)
        vectorizer = TfidfVectorizer(max_features=500, min_df=2)
        if is_training:
            vectorizer.fit(text_data)
            joblib.dump(vectorizer, self.VECTORIZER_PATH)
        else:
            raise FileNotFoundError(f"Vectorizer not found at {self.VECTORIZER_PATH}. Run in training mode first.")
        return vectorizer

    def _load_or_fit_scaler(self, numeric_data: pd.DataFrame, is_training: bool) -> StandardScaler:
        if os.path.exists(self.SCALER_PATH) and not is_training:
            return joblib.load(self.SCALER_PATH)
        scaler = StandardScaler()
        if is_training:
            scaler.fit(numeric_data)
            joblib.dump(scaler, self.SCALER_PATH)
        else:
            raise FileNotFoundError(f"Scaler not found at {self.SCALER_PATH}. Run in training mode first.")
        return scaler

    def handle(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        numeric_cols = ['age', 'exp_total']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df[numeric_cols] = df[numeric_cols].fillna(0)

        text_corpus = df['position_name'].fillna('') + " " + df['city_name'].fillna('')
        vectorizer = self._load_or_fit_vectorizer(text_corpus, is_training)
        text_features = vectorizer.transform(text_corpus).toarray()
        text_df = pd.DataFrame(text_features, columns=[f'tf_{i}' for i in range(text_features.shape[1])],
                               index=df.index)

        scaler = self._load_or_fit_scaler(df[numeric_cols], is_training)
        scaled_values = scaler.transform(df[numeric_cols])
        scaled_df = pd.DataFrame(scaled_values, columns=[f'{c}_scaled' for c in numeric_cols], index=df.index)

        col_salary = find_column_name(df, ['ЗП'])

        res_df = pd.concat([
            df[[col_salary, 'is_male', 'position_name', 'exp_total', 'city_name']],
            scaled_df,
            text_df
        ], axis=1)

        print(f"[{self.__class__.__name__}] Применены TF-IDF и StandardScaler.")
        return super().handle(res_df)