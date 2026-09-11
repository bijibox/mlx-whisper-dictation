"""Состояние редактируемого словаря подсказок для распознавания."""

from dataclasses import dataclass

WHISPER_DICTIONARY_LIMIT = 223
QWEN_DICTIONARY_LIMIT = 1024


@dataclass(frozen=True)
class DictionaryBudget:
    """Хранит точный расход токенов и причину запрета сохранения."""

    tokens: int
    limit: int
    note: str
    error: str = ""

    @property
    def remaining(self) -> int:
        """Возвращает остаток лимита; отрицательное значение означает превышение."""
        return self.limit - self.tokens

    @property
    def valid(self) -> bool:
        """Разрешает сохранение только после успешного подсчёта в пределах лимита."""
        return not self.error and self.remaining >= 0

    @property
    def status(self) -> str:
        """Формирует понятный пользователю счётчик или сообщение об ошибке."""
        if self.error:
            return self.error
        if self.remaining < 0:
            return f"Токены: {self.tokens} / {self.limit}. Превышение: {-self.remaining}."
        return f"Токены: {self.tokens} / {self.limit}. Осталось: {self.remaining}."


def dictionary_backend(model_name: str) -> str | None:
    """Определяет поддержку текстовой подсказки выбранной ASR-моделью."""
    basename = model_name.rsplit("/", maxsplit=1)[-1].lower()
    if basename.startswith("qwen3-asr"):
        return "qwen"
    if "whisper" in basename:
        return "whisper"
    return None
