"""Runtime-обёртка над mlx_whisper для локальной транскрибации."""

from __future__ import annotations

import inspect
import logging
import threading
from typing import Any

import mlx_whisper
import numpy as np
from tqdm import tqdm

from ..domain.constants import Config
from ..domain.transcription import RemoveRepeatedTranscriptRule, has_adjacent_repeated_passage
from .asr_dictionary import measure_asr_dictionary

LOGGER = logging.getLogger(__name__)
COMPRESSION_RATIO_THRESHOLD = 2.4


def configure_tqdm_thread_lock() -> None:
    """Использует потоковый lock для прогресса ASR без лишнего semaphore при выходе."""
    tqdm.set_lock(threading.RLock())


def _transcribe_chunks(
    audio: np.ndarray[Any, Any], prompt: str | None, kwargs: dict[str, Any], language: str | None,
) -> dict[str, Any]:
    """Распознаёт те же 30-секундные части с подсказкой или без неё."""
    chunk_samples = Config.AUDIO_SAMPLE_RATE * 30
    result: dict[str, Any] = {"text": "", "segments": [], "language": language}
    texts = []
    for start in range(0, len(audio), chunk_samples):
        part_kwargs = {**kwargs, **({"initial_prompt": prompt} if prompt else {})}
        part = mlx_whisper.transcribe(audio[start : start + chunk_samples], **part_kwargs)
        texts.append(str(part.get("text", "")).strip())
        result["language"] = part.get("language", result["language"])
        offset = start / Config.AUDIO_SAMPLE_RATE
        for segment in part.get("segments", []):
            shifted = dict(segment)
            for key in ("start", "end"):
                if key in shifted:
                    shifted[key] += offset
            result["segments"].append(shifted)
    result["text"] = " ".join(text for text in texts if text)
    return result


def _has_asr_repetition(result: dict[str, Any]) -> bool:
    """Определяет зацикленный результат и по тексту, и по метрике сегмента Whisper."""
    text = str(result.get("text", ""))
    if has_adjacent_repeated_passage(text) or RemoveRepeatedTranscriptRule().apply(text) != text:
        return True
    for segment in result.get("segments", []):
        if not isinstance(segment, dict):
            continue
        try:
            if float(segment.get("compression_ratio", 0)) > COMPRESSION_RATIO_THRESHOLD:
                return True
        except (TypeError, ValueError):
            continue
    return False


def run_whisper_transcription(
    audio_data: object, model_name: str, language: str | None, *, dictionary: str = "",
) -> dict[str, Any]:
    """Запускает MLX Whisper и при цикле словаря повторяет проход без подсказки."""
    configure_tqdm_thread_lock()
    kwargs: dict[str, Any] = {
        "language": language,
        "path_or_hf_repo": model_name,
        "condition_on_previous_text": False,
        "hallucination_silence_threshold": 2.0,
        "temperature": 0.0,
    }
    optional_kwargs = {
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD,
        "logprob_threshold": -1.0,
    }
    try:
        signature = inspect.signature(mlx_whisper.transcribe)
    except (TypeError, ValueError):
        signature = None
    accepts_kwargs = signature is None or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()
    )
    if accepts_kwargs:
        kwargs.update(optional_kwargs)
    elif signature is not None:
        kwargs.update({key: value for key, value in optional_kwargs.items() if key in signature.parameters})

    prompt = dictionary.strip()
    warning = ""
    if prompt:
        budget = measure_asr_dictionary(model_name, prompt)
        if not budget.valid:
            warning = f"Словарь не применён: {budget.status} Откройте редактор словаря."
            prompt = ""
    if prompt:
        # MLX сбрасывает initial_prompt после первого окна при condition_on_previous_text=False.
        # Отдельный вызов для каждой части сохраняет словарь без переноса распознанного текста.
        audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
        result = _transcribe_chunks(audio, prompt, kwargs, language)
        if _has_asr_repetition(result):
            LOGGER.warning("🔄 Обнаружен повтор в ASR со словарём; повторяю распознавание без подсказки")
            try:
                candidate = _transcribe_chunks(audio, None, kwargs, language)
            except Exception:
                LOGGER.exception("⚠️ Повторный ASR-проход без словаря не удался; сохраняю первый результат")
            else:
                if candidate["text"].strip() and not _has_asr_repetition(candidate):
                    candidate["dictionary_original_text"] = result["text"]
                    result = candidate
                    LOGGER.info("✅ Повторный ASR-проход без словаря убрал повтор")
                else:
                    LOGGER.warning("⚠️ Повторный ASR-проход не дал чистый текст; сохраняю первый результат")
    else:
        result = mlx_whisper.transcribe(audio_data, **kwargs)
    if warning:
        result["dictionary_warning"] = warning
    return result
