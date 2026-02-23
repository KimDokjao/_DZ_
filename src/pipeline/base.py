from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Optional

class Handler(ABC):
    """
    Базовый класс для обработчиков в паттерне 'Цепочка ответственности'.
    Определяет механизм связывания и дефолтное поведение передачи запроса по цепочке.
    """
    _next: Optional['Handler'] = None

    def set_next(self, handler: 'Handler') -> 'Handler':
        """
        Устанавливает следующий обработчик в цепочке.

        Args:
            handler: Следующий обработчик (экземпляр Handler).

        Returns:
            Установленный обработчик, для удобства связывания в цепь.
        """
        self._next = handler
        return handler

    @abstractmethod
    def handle(self, data: Any) -> Any:
        """
        Абстрактный метод для обработки данных.
        Конкретные обработчики должны переопределять этот метод,
        выполнять свою специфическую логику, а затем вызывать `super().handle(processed_data)`
        для продолжения передачи данных по цепочке.
        """
        if self._next:
            return self._next.handle(data)
        return data