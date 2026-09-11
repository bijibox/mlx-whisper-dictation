"""Локальная токенизация и начальное содержимое словаря распознавания."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlx_whisper.tokenizer import get_tokenizer

from ..domain.asr_dictionary import (
    QWEN_DICTIONARY_LIMIT,
    WHISPER_DICTIONARY_LIMIT,
    DictionaryBudget,
    dictionary_backend,
)
from ..domain.constants import Config

if TYPE_CHECKING:
    from ..domain.ports import SettingsStoreProtocol


def initialize_asr_dictionary(settings_store: SettingsStoreProtocol) -> None:
    """Один раз заполняет словарь из ресурса, сохраняя в том числе намеренно пустой текст."""
    if not settings_store.contains_key(Config.DEFAULTS_KEY_ASR_DICTIONARY):
        seed = Path(__file__).with_name("asr_dictionary.txt").read_text(encoding="utf-8").strip()
        settings_store.save_str(Config.DEFAULTS_KEY_ASR_DICTIONARY, seed)


@lru_cache(maxsize=4)
def _qwen_tokenizer(model_name: str) -> Any:
    """Читает только токенизатор уже скачанной модели, без сети и загрузки весов."""
    return import_module("transformers").AutoTokenizer.from_pretrained(model_name, local_files_only=True)


def measure_asr_dictionary(model_name: str, text: str, *, tokenizer: Any = None) -> DictionaryBudget:
    """Считает токены тем же способом, которым текст подаётся выбранному backend."""
    backend = dictionary_backend(model_name)
    limit = QWEN_DICTIONARY_LIMIT if backend == "qwen" else WHISPER_DICTIONARY_LIMIT
    note = {
        "whisper": "Whisper: словарь подсказывает написание слов. Пустой текст отключает подсказку.",
        "qwen": "Qwen3-ASR: лимит словаря в приложении — 1024 токена. Пустой текст отключает подсказку.",
        None: "Эта модель не использует словарь. Можно редактировать его для Whisper и Qwen3-ASR; показан лимит Whisper.",
    }[backend]
    normalized = text.strip()
    if not normalized:
        return DictionaryBudget(0, limit, note)
    try:
        if backend == "qwen":
            tokenizer = tokenizer if tokenizer is not None else _qwen_tokenizer(model_name)
            ids = tokenizer.encode(normalized + "\n", add_special_tokens=False)
            if set(ids).intersection(tokenizer.all_special_ids):
                return DictionaryBudget(0, limit, note, "Служебные токены модели в словаре запрещены.")
        else:
            multilingual = ".en" not in model_name.rsplit("/", maxsplit=1)[-1].lower()
            ids = get_tokenizer(multilingual).encode(" " + normalized)
        return DictionaryBudget(len(ids), limit, note)
    except Exception:
        error = (
            "Не удалось посчитать токены. Сначала загрузите выбранную Qwen3-ASR через меню модели."
            if backend == "qwen"
            else "Не удалось посчитать токены. Удалите служебные токены вида <|…|> из словаря."
        )
        return DictionaryBudget(0, limit, note, error)
