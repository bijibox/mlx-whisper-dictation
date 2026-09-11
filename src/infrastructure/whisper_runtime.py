"""Runtime-обёртка над mlx_whisper для локальной транскрибации."""

from __future__ import annotations

import inspect
from typing import Any

import mlx_whisper
import numpy as np

from ..domain.constants import Config
from .asr_dictionary import measure_asr_dictionary


def run_whisper_transcription(
    audio_data: object, model_name: str, language: str | None, *, dictionary: str = "",
) -> dict[str, Any]:
    """Запускает один проход mlx_whisper с фиксированными runtime-параметрами."""
    kwargs: dict[str, Any] = {
        "language": language,
        "path_or_hf_repo": model_name,
        "condition_on_previous_text": False,
        "hallucination_silence_threshold": 2.0,
        "temperature": 0.0,
    }
    optional_kwargs = {
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": 2.4,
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
        chunk_samples = Config.AUDIO_SAMPLE_RATE * 30
        result: dict[str, Any] = {"text": "", "segments": [], "language": language}
        texts = []
        for start in range(0, len(audio), chunk_samples):
            part = mlx_whisper.transcribe(audio[start : start + chunk_samples], initial_prompt=prompt, **kwargs)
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
    else:
        result = mlx_whisper.transcribe(audio_data, **kwargs)
    if warning:
        result["dictionary_warning"] = warning
    return result
