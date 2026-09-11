"""Локальный runtime пресетов Whisper в формате Transformers/Safetensors на MPS/CPU."""

from __future__ import annotations

import gc
import json
import logging
import threading
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from ..domain.asr_dictionary import WHISPER_DICTIONARY_LIMIT
from ..domain.constants import Config

LOGGER = logging.getLogger(__name__)
_MAX_AUDIO_SECONDS = 30
_RUN_LOCK = threading.Lock()


@dataclass
class WhisperTransformersRuntime:
    """Хранит загруженную модель, процессор и параметры локального устройства."""

    model: Any
    processor: Any
    torch: Any
    device: str
    dtype: Any


@dataclass(frozen=True)
class _ModelPreset:
    """Фиксирует источник весов и отличия локального запуска Whisper-пресета."""

    repo: str
    revision: str
    force_russian: bool = False
    prefer_bfloat16: bool = False
    use_timestamps: bool = False


_MODEL_PRESETS = {
    Config.OPENAI_WHISPER_MODEL_REPO.lower(): _ModelPreset(
        Config.OPENAI_WHISPER_MODEL_REPO,
        Config.OPENAI_WHISPER_REVISION,
        use_timestamps=True,
    ),
    Config.WHISPER_RUSSIAN_MODEL_REPO.lower(): _ModelPreset(
        Config.WHISPER_RUSSIAN_MODEL_REPO,
        Config.WHISPER_RUSSIAN_REVISION,
        force_russian=True,
    ),
    Config.NOESIS_WHISPER_MODEL_REPO.lower(): _ModelPreset(
        Config.NOESIS_WHISPER_MODEL_REPO,
        Config.NOESIS_WHISPER_REVISION,
        prefer_bfloat16=True,
    ),
}
_MODEL_CACHE: dict[str, WhisperTransformersRuntime] = {}

_SNAPSHOT_FILES = (
    "config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "normalizer.json", "vocab.json", "merges.txt", "model.safetensors", "model-*.safetensors", "model.safetensors.index.json",
)


def _complete_snapshot(path: Path) -> bool:
    """Проверяет наличие процессора, токенизатора и всех весов в локальном снимке."""
    required = ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json")
    if not all((path / name).is_file() for name in required):
        return False
    if not (path / "tokenizer.json").is_file() and not all((path / name).is_file() for name in ("vocab.json", "merges.txt")):
        return False
    if (path / "model.safetensors").is_file():
        return True
    try:
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weights = index["weight_map"].values()
        return bool(weights) and all((path / name).is_file() for name in weights)
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


def _resolve_model_snapshot(preset: _ModelPreset) -> str:
    """Использует полный кэш без сети; при отсутствии файлов скачивает только недостающее."""
    try:
        cached_path = Path(snapshot_download(preset.repo, revision=preset.revision, local_files_only=True))
    except LocalEntryNotFoundError:
        cached_path = None
    if cached_path is not None and _complete_snapshot(cached_path):
        LOGGER.info("🧠 Локальный кэш %s найден; загружаю веса с диска в память без скачивания", preset.repo)
        return str(cached_path)
    LOGGER.info("🧠 Кэш %s неполный; скачиваю недостающие файлы модели", preset.repo)
    downloaded_path = Path(snapshot_download(preset.repo, revision=preset.revision, allow_patterns=list(_SNAPSHOT_FILES)))
    if not _complete_snapshot(downloaded_path):
        raise RuntimeError(f"В локальном кэше {preset.repo} не хватает файлов модели или токенизатора.")
    return str(downloaded_path)


def is_transformers_whisper_model(model_name: str) -> bool:
    """Отличает исходный Transformers checkpoint от моделей в формате MLX."""
    return model_name.strip().lower() in _MODEL_PRESETS


def load_transformers_whisper_runtime(model_name: str) -> WhisperTransformersRuntime:
    """Загружает зафиксированные Safetensors с подходящей для устройства точностью."""
    preset = _MODEL_PRESETS[model_name.strip().lower()]
    try:
        torch = import_module("torch")
        transformers = import_module("transformers")
    except ImportError as error:
        raise RuntimeError(
            "Для Whisper в формате Transformers нужны torch и transformers. Выполните `uv sync --dev`."
        ) from error

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    if device == "mps" and preset.prefer_bfloat16 and torch.backends.mps.is_macos_or_newer(14, 0):
        dtype = torch.bfloat16
    source = _resolve_model_snapshot(preset)
    LOGGER.info("🧠 Загрузка %s в память: устройство=%s, точность=%s", preset.repo, device, dtype)
    processor = transformers.AutoProcessor.from_pretrained(
        source,
        local_files_only=True,
    )
    model = transformers.WhisperForConditionalGeneration.from_pretrained(
        source,
        local_files_only=True,
        dtype=dtype,
        use_safetensors=True,
        attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()
    LOGGER.info("🧠 %s загружена: устройство=%s, точность=%s", preset.repo, device, dtype)
    return WhisperTransformersRuntime(model=model, processor=processor, torch=torch, device=device, dtype=dtype)


def _release_cached_models(keep_model: str | None = None) -> None:
    """Под блокировкой runtime освобождает веса всех пресетов, кроме выбранного."""
    for model_repo in tuple(_MODEL_CACHE):
        if model_repo == keep_model:
            continue
        cached = _MODEL_CACHE.pop(model_repo)
        torch, device = cached.torch, cached.device
        del cached
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


def release_transformers_whisper_runtime() -> None:
    """Освобождает Transformers Whisper перед распознаванием другим ASR-backend."""
    with _RUN_LOCK:
        _release_cached_models()


def _get_cached_runtime(model_repo: str) -> WhisperTransformersRuntime:
    """Под блокировкой runtime загружает и сохраняет выбранный пресет."""
    _release_cached_models(keep_model=model_repo)
    runtime = _MODEL_CACHE.get(model_repo)
    if runtime is None:
        runtime = load_transformers_whisper_runtime(model_repo)
        _MODEL_CACHE[model_repo] = runtime
    return runtime


def prepare_transformers_whisper_model(model_name: str) -> None:
    """Загружает веса и процессор в тот же кэш, который использует диктовка."""
    preset = _MODEL_PRESETS[model_name.strip().lower()]
    with _RUN_LOCK:
        _get_cached_runtime(preset.repo)


def run_transformers_whisper_transcription(
    audio_data: Any, model_name: str, language: str | None, *, dictionary: str = "",
) -> dict[str, Any]:
    """Распознаёт речь из памяти, сохраняя язык и все 30-секундные части записи."""
    preset = _MODEL_PRESETS[model_name.strip().lower()]
    normalized_language = language.strip().lower().replace("_", "-").split("-", maxsplit=1)[0] if language else None
    normalized_language = normalized_language or None
    if preset.force_russian:
        if normalized_language not in {None, "ru", "russian"}:
            LOGGER.warning("🧠 Whisper Large V3 Russian использует русский язык; настройка %s игнорируется", language)
        normalized_language = "ru"
    audio = np.ascontiguousarray(np.asarray(audio_data, dtype=np.float32).reshape(-1))
    result: dict[str, Any] = {"text": "", "language": normalized_language, "segments": [], "total_tokens": 0}
    if not audio.size:
        return result

    text_parts: list[str] = []
    chunk_samples = Config.AUDIO_SAMPLE_RATE * _MAX_AUDIO_SECONDS
    with _RUN_LOCK:
        runtime = _get_cached_runtime(preset.repo)

        prompt_kwargs: dict[str, Any] = {}
        if dictionary.strip():
            try:
                prompt_ids = runtime.processor.get_prompt_ids(dictionary.strip(), return_tensors="pt")
                limit = min(WHISPER_DICTIONARY_LIMIT, runtime.model.config.max_target_positions // 2 - 1)
                if len(prompt_ids) - 1 > limit:
                    raise ValueError(f"Лимит словаря: {limit} токена.")
                prompt_kwargs["prompt_ids"] = prompt_ids.to(device=runtime.device)
                # Учитываем весь префикс в max_length, не наследуем max_new_tokens из пресета.
                prompt_kwargs["max_new_tokens"] = None
            except ValueError as error:
                result["dictionary_warning"] = f"Словарь не применён: {error} Откройте редактор словаря."

        special_ids = set(runtime.processor.tokenizer.all_special_ids)
        if preset.use_timestamps:
            special_ids.update(runtime.processor.tokenizer.timestamp_ids())
        with runtime.torch.inference_mode():
            for chunk_start in range(0, len(audio), chunk_samples):
                chunk = audio[chunk_start : chunk_start + chunk_samples]
                inputs = runtime.processor(
                    chunk,
                    sampling_rate=Config.AUDIO_SAMPLE_RATE,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                generated = runtime.model.generate(
                    input_features=inputs.input_features.to(device=runtime.device, dtype=runtime.dtype),
                    attention_mask=inputs.attention_mask.to(device=runtime.device),
                    language=normalized_language,
                    task="transcribe",
                    num_beams=5,
                    do_sample=False,
                    # Временные метки предотвращают повтор фразы у OpenAI со словарём и beam search.
                    return_timestamps=preset.use_timestamps,
                    condition_on_prev_tokens=False,
                    max_length=runtime.model.config.max_target_positions,
                    **prompt_kwargs,
                )
                token_ids = generated.cpu().tolist()
                text = str(runtime.processor.batch_decode(token_ids, skip_special_tokens=True)[0]).strip()
                if text:
                    text_parts.append(text)
                token_count = sum(token not in special_ids for token in token_ids[0])
                result["total_tokens"] += token_count
                result["segments"].append(
                    {
                        "text": text,
                        "start": chunk_start / Config.AUDIO_SAMPLE_RATE,
                        "end": (chunk_start + len(chunk)) / Config.AUDIO_SAMPLE_RATE,
                        "tokens": token_count,
                    }
                )
    result["text"] = " ".join(text_parts)
    return result
