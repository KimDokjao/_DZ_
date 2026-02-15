import re
import numpy as np
import pandas as pd

def extract_age(text: str) -> float:
    """Извлекает возраст в годах из текстовой строки."""
    if not isinstance(text, str):
        return np.nan
    match = re.search(r'(\d+)\s+(?:год|года|лет)', text, re.IGNORECASE)
    return float(match.group(1)) if match else np.nan

def extract_experience_months(text: str) -> float:
    """Извлекает опыт работы в месяцах из текстовой строки."""
    s = str(text).lower()
    if 'не указано' in s or s == 'nan' or not isinstance(text, str):
        return np.nan

    years_match = re.search(r'(\d+)\s*(?:год|лет|года)', s)
    months_match = re.search(r'(\d+)\s*(?:месяц|месяца|месяцев)', s)

    years = int(years_match.group(1)) if years_match else 0
    months = int(months_match.group(1)) if months_match else 0

    if years == 0 and months == 0 and not (years_match or months_match):
        return np.nan

    if years > 100:
        years = 0

    return float(years * 12 + months)

def extract_salary(text: str) -> float:
    """
    Извлекает числовое значение зарплаты из текстовой строки и конвертирует в рубли.
    Поддерживает USD, EUR, KZT, UAH/ГРН. Курсы приблизительные на февраль 2026.
    """
    if not isinstance(text, str):
        return np.nan

    num_match = re.sub(r'[^\d]', '', text)
    if not num_match:
        return np.nan
    amount = float(num_match)

    text_upper = text.upper()
    if 'USD' in text_upper:
        amount *= 90.0
    elif 'EUR' in text_upper:
        amount *= 98.0
    elif 'KZT' in text_upper:
        amount *= 0.20
    elif 'ГРН' in text_upper or 'UAH' in text_upper:
        amount *= 2.5

    return amount

def extract_city_name(text: str) -> str:
    """Извлекает название города из текстовой строки (часть до первой запятой)."""
    if not isinstance(text, str):
        return ""
    return text.split(',')[0].strip()

def extract_position_name(text: str) -> str:
    """Возвращает название должности, обрабатывая NaN."""
    if not isinstance(text, str) or pd.isna(text):
        return "не указана"
    return text.strip()

def is_it_developer(position_text: str) -> bool:
    """
    Определяет, относится ли должность к IT-разработке, на основе ключевых слов.
    """
    if not isinstance(position_text, str):
        return False
    s = position_text.lower()
    it_keywords = [
        'разработчик', 'developer', 'программист', 'engineer', 'инженер',
        'backend', 'frontend', 'fullstack', 'qa', 'тестировщик', 'devops',
        'python', 'java', 'c++', 'javascript', 'php', 'go', 'data scientist',
        'ml', 'ai', 'android', 'ios', 'web developer', 'системный администратор',
        'аналитик данных', 'scrum master', 'project manager it'
    ]
    return any(kw in s for kw in it_keywords)

def extract_level_keywords(text: str) -> str:
    """
    Извлекает уровень специалиста (junior, middle, senior) из названия должности
    по ключевым словам. Возвращает 'unknown', если уровень не определен.
    """
    if not isinstance(text, str):
        return 'unknown'
    s = text.lower()

    senior_keywords = ['senior', 'ведущий', 'lead', 'главный', 'principal', 'архитектор', 'architect', 'тимлид', 'team lead']
    if any(kw in s for kw in senior_keywords):
        return 'senior'

    junior_keywords = ['junior', 'младший', 'стажер', 'intern', 'trainee', 'джуниор']
    if any(kw in s for kw in junior_keywords):
        return 'junior'

    middle_keywords = ['middle', 'мидл', 'специалист']
    if any(kw in s for kw in middle_keywords):
        return 'middle'

    return 'unknown'

def classify_developer_level(experience_months: float, position_level_keyword: str) -> str:
    """
    Классифицирует уровень разработчика (junior, middle, senior) на основе
    опыта работы в месяцах и уровня, извлеченного из названия должности.
    Приоритет отдается явным ключевым словам из должности.
    """
    if position_level_keyword in ['senior', 'junior']:
        return position_level_keyword

    if np.isnan(experience_months):
        return 'junior'

    if experience_months < 12:
        return 'junior'
    elif 12 <= experience_months <= 36:
        return 'middle'
    else:
        return 'senior'