"""Сценарии подсчёта, сохранения и применения редактируемого ASR-словаря."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from mlx_whisper.tokenizer import get_tokenizer
from src.domain.asr_dictionary import DictionaryBudget
from src.domain.constants import Config
from src.domain.transcription import has_adjacent_repeated_passage
from src.domain.types import TranscriberPreferences
from src.infrastructure import asr_dictionary as dictionary_module
from src.infrastructure import asr_runtime, whisper_runtime
from src.use_cases.settings import SettingsUseCases
from src.use_cases.transcription import TranscriptionUseCases


def capture_call(calls, value, result):
    calls.append(value)
    return result


class MemorySettings:
    """Хранит пользовательские изменения между экземплярами транскрайбера."""

    def __init__(self):
        self.values = {}

    def contains_key(self, key):
        return key in self.values

    def load_str(self, key, fallback=None):
        return self.values.get(key, fallback)

    def load_bool(self, key, fallback):
        return self.values.get(key, fallback)

    def load_int(self, key, fallback):
        return self.values.get(key, fallback)

    def save_str(self, key, value):
        self.values[key] = value


@pytest.mark.parametrize("saved", [None, "Свой словарь, Jira", ""])
def test_seed_is_applied_only_once_and_never_overwrites_user_text(saved):
    store = cast("Any", MemorySettings())
    if saved is not None:
        store.save_str(Config.DEFAULTS_KEY_ASR_DICTIONARY, saved)
    dictionary_module.initialize_asr_dictionary(store)
    dictionary_module.initialize_asr_dictionary(store)

    restored = TranscriberPreferences.from_store(store).asr_dictionary
    if saved is None:
        assert "хардкодить" in restored
        assert "vLLM, SGLang, LiteLLM" in restored
        assert dictionary_module.measure_asr_dictionary(Config.WHISPER_RUSSIAN_MODEL_REPO, restored).valid
    else:
        assert restored == saved


@pytest.mark.parametrize("text", ["", "   \n", " Jira, MCP, хардкодить ", "Словарь\nQwen, DeepSeek", "<|startoftranscript|>"])
def test_whisper_counter_uses_real_tokenizer_and_rejects_control_tokens(text):
    budget = dictionary_module.measure_asr_dictionary(Config.WHISPER_RUSSIAN_MODEL_REPO, text)
    if "<|" in text:
        assert not budget.valid
        assert budget.error
    else:
        expected = len(get_tokenizer(True).encode(" " + text.strip())) if text.strip() else 0
        assert budget.tokens == expected
        assert budget.remaining == 223 - expected


@pytest.mark.parametrize(("count", "valid"), [(223, True), (224, False)])
def test_whisper_limit_accepts_exact_boundary_and_rejects_overflow(count, valid):
    text = " test" * count
    budget = dictionary_module.measure_asr_dictionary(Config.DEFAULT_MODEL_NAME, text)
    assert budget.tokens == count
    assert budget.valid is valid
    assert ("Превышение" in budget.status) is not valid


def test_gigaam_editor_explains_dictionary_is_inactive():
    budget = dictionary_module.measure_asr_dictionary(Config.GIGAAM_MODEL_REPO, "Jira")
    assert budget.valid
    assert "не использует словарь" in budget.note
    assert budget.limit == 223


def test_qwen_counter_uses_its_tokenizer_and_preserves_runtime_newline(monkeypatch):
    calls: list[Any] = []
    tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: capture_call(calls, (text, kwargs), [5] * 1024),
        all_special_ids=[99],
    )
    monkeypatch.setattr(dictionary_module, "_qwen_tokenizer", lambda _name: tokenizer)
    budget = dictionary_module.measure_asr_dictionary("mlx-community/Qwen3-ASR-1.7B-8bit", " Jira ")
    assert calls == [("Jira\n", {"add_special_tokens": False})]
    assert budget.valid
    assert budget.remaining == 0
    tokenizer.encode = lambda *args, **kwargs: [5] * 1025
    assert not dictionary_module.measure_asr_dictionary("Qwen3-ASR", "Jira").valid
    tokenizer.encode = lambda *args, **kwargs: [99]
    assert not dictionary_module.measure_asr_dictionary("Qwen3-ASR", "<|im_start|>").valid


def test_missing_qwen_tokenizer_disables_save_without_downloading_weights(monkeypatch):
    def unavailable(_name):
        raise OSError("Нет локального токенизатора")

    monkeypatch.setattr(dictionary_module, "_qwen_tokenizer", unavailable)
    budget = dictionary_module.measure_asr_dictionary("Qwen3-ASR", "Jira")
    assert not budget.valid
    assert "Сначала загрузите" in budget.status
    assert dictionary_module.measure_asr_dictionary("Qwen3-ASR", "").valid


def test_qwen_tokenizer_loader_is_local_and_cached(monkeypatch):
    calls: list[Any] = []
    tokenizer = object()
    monkeypatch.setattr(dictionary_module, "import_module", lambda _name: SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda name, **kw: capture_call(calls, (name, kw), tokenizer)),
    ))
    dictionary_module._qwen_tokenizer.cache_clear()
    try:
        assert dictionary_module._qwen_tokenizer("Qwen3-ASR") is tokenizer
        assert dictionary_module._qwen_tokenizer("Qwen3-ASR") is tokenizer
        assert calls == [("Qwen3-ASR", {"local_files_only": True})]
    finally:
        dictionary_module._qwen_tokenizer.cache_clear()


def make_settings_scenario():
    store = cast("Any", MemorySettings())
    transcriber = TranscriptionUseCases("mlx-community/whisper-large-v3-turbo", settings_store=store)
    runtime = SimpleNamespace(measure_asr_dictionary=lambda text: dictionary_module.measure_asr_dictionary(transcriber.model_name, text))
    settings = SettingsUseCases(runtime, store, None, transcriber, None, None, lambda: None)
    return store, transcriber, settings


def test_edit_save_restart_and_clear_dictionary():
    store, transcriber, settings = make_settings_scenario()
    settings.change_asr_dictionary("  Jira, хардкодить \n")
    assert transcriber.asr_dictionary == "Jira, хардкодить"
    assert TranscriberPreferences.from_store(store).asr_dictionary == transcriber.asr_dictionary
    settings.change_asr_dictionary("")
    dictionary_module.initialize_asr_dictionary(store)
    assert TranscriberPreferences.from_store(store).asr_dictionary == ""


def test_overflow_and_storage_error_keep_previous_dictionary(monkeypatch):
    store, transcriber, settings = make_settings_scenario()
    settings.change_asr_dictionary("Jira")
    with pytest.raises(ValueError, match="Превышение"):
        settings.change_asr_dictionary(" test" * 224)
    assert transcriber.asr_dictionary == "Jira"
    assert store.values[Config.DEFAULTS_KEY_ASR_DICTIONARY] == "Jira"

    def fail(*_args):
        raise OSError("Ошибка записи")

    monkeypatch.setattr(store, "save_str", fail)
    with pytest.raises(OSError):
        settings.change_asr_dictionary("MCP")
    assert transcriber.asr_dictionary == "Jira"


def test_transcriber_passes_saved_dictionary_and_reports_fallback():
    _, transcriber, settings = make_settings_scenario()
    settings.change_asr_dictionary("Jira")
    calls: list[Any] = []
    notices: list[tuple[str, str]] = []
    transcriber._transcription_runner = lambda audio, model, language, **kwargs: capture_call(calls, kwargs, {
        "text": "Диктовка сохранена", "dictionary_warning": "Словарь не применён",
    })
    transcriber._notify_user_runtime = lambda *args: notices.append(args)
    assert transcriber._run_transcription(np.ones(16000), "ru")["text"] == "Диктовка сохранена"
    assert calls == [{"dictionary": "Jira"}]
    assert notices == [("Словарь распознавания", "Словарь не применён")]
    settings.change_asr_dictionary("")
    transcriber._run_transcription(np.ones(16000), "ru")
    assert calls[-1] == {}


@pytest.mark.parametrize(("model", "target", "supported"), [
    (Config.WHISPER_RUSSIAN_MODEL_REPO, "run_transformers_whisper_transcription", True),
    (Config.NOESIS_WHISPER_MODEL_REPO, "run_transformers_whisper_transcription", True),
    (Config.DEFAULT_MODEL_NAME, "run_whisper_transcription", True),
    ("mlx-community/Qwen3-ASR-1.7B-8bit", "run_qwen_transcription", True),
    (Config.GIGAAM_MODEL_REPO, "run_gigaam_transcription", False),
    (Config.GIGAAM_MULTILINGUAL_LARGE_CTC_MODEL, "run_gigaam_multilingual_transcription", False),
])
def test_dictionary_reaches_only_supported_backends(monkeypatch, model, target, supported):
    calls: list[Any] = []
    monkeypatch.setattr(asr_runtime, target, lambda audio, model, language, **kwargs: capture_call(calls, kwargs, {"text": "готово"}))
    monkeypatch.setattr(asr_runtime, "release_transformers_whisper_runtime", lambda: None)
    monkeypatch.setattr(asr_runtime, "measure_asr_dictionary", lambda *_args: DictionaryBudget(4, 223, ""))
    result = asr_runtime.run_asr_transcription(np.ones(16000), model, "ru", dictionary=" Jira ")
    assert calls == ([{"dictionary": "Jira"}] if supported else [{}])
    assert result["text"] == "готово"


def test_switch_to_smaller_limit_preserves_speech_and_warns(monkeypatch):
    calls: list[Any] = []
    monkeypatch.setattr(asr_runtime, "release_transformers_whisper_runtime", lambda: None)
    monkeypatch.setattr(asr_runtime, "run_whisper_transcription", lambda *args, **kwargs: capture_call(calls, kwargs, {"text": "готово"}))
    result = asr_runtime.run_asr_transcription(np.ones(16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary=" test" * 224)
    assert calls == [{}]
    assert result["text"] == "готово"
    assert "Превышение" in result["dictionary_warning"]


@pytest.mark.parametrize("count", [1024, 1025])
def test_qwen_uses_loaded_tokenizer_and_context_without_losing_speech(monkeypatch, count):
    calls: list[Any] = []
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [5] * count, all_special_ids=[99])

    def generate(audio, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text="готово", language="Russian")

    model = SimpleNamespace(_tokenizer=tokenizer, generate=generate)
    monkeypatch.setattr(asr_runtime, "_get_cached_qwen_model", lambda _name: model)
    monkeypatch.setattr(asr_runtime, "mx", SimpleNamespace(array=lambda audio, **_kwargs: audio, float32="float32"))
    result = asr_runtime.run_qwen_transcription(np.ones(16000), "Qwen3-ASR", "ru", dictionary=" Jira ")
    assert result["text"] == "готово"
    if count == 1024:
        assert calls == [{"system_prompt": "Jira", "language": "Russian"}]
    else:
        assert calls == [{"language": "Russian"}]
        assert "dictionary_warning" in result


def test_mlx_dictionary_is_reapplied_to_long_audio_including_tail(monkeypatch):
    calls: list[Any] = []

    def transcribe(audio, **kwargs):
        calls.append((len(audio), kwargs))
        return {"text": f"часть{len(calls)}", "language": "ru", "segments": [{"start": 0, "end": len(audio) / 16000, "tokens": [1]}]}

    monkeypatch.setattr(whisper_runtime.mlx_whisper, "transcribe", transcribe)
    result = whisper_runtime.run_whisper_transcription(np.ones(61 * 16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary="Jira")
    assert [count for count, _kwargs in calls] == [480000, 480000, 16000]
    assert all(kwargs["initial_prompt"] == "Jira" for _, kwargs in calls)
    assert all(kwargs["condition_on_previous_text"] is False for _, kwargs in calls)
    assert result["text"] == "часть1 часть2 часть3"
    assert [segment["start"] for segment in result["segments"]] == [0, 30, 60]
    assert result["segments"][-1]["end"] == 61


def test_mlx_empty_dictionary_preserves_original_call_and_invalid_dictionary_falls_back(monkeypatch):
    calls: list[Any] = []
    monkeypatch.setattr(whisper_runtime.mlx_whisper, "transcribe", lambda audio, **kwargs: capture_call(calls, kwargs, {"text": "готово"}))
    audio = np.ones(16000)
    whisper_runtime.run_whisper_transcription(audio, Config.DEFAULT_MODEL_NAME, "ru", dictionary="")
    result = whisper_runtime.run_whisper_transcription(audio, Config.DEFAULT_MODEL_NAME, "ru", dictionary=" test" * 224)
    assert all("initial_prompt" not in kwargs for kwargs in calls)
    assert "dictionary_warning" in result


def test_mlx_retries_repeated_passage_without_dictionary(monkeypatch):
    calls: list[dict[str, Any]] = []
    raw = "Проверь проект. Проверь проект. Затем открой задачу."

    def transcribe(_audio, **kwargs):
        calls.append(kwargs)
        return {"text": raw if "initial_prompt" in kwargs else "Проверь проект. Затем открой задачу.", "segments": []}

    monkeypatch.setattr(whisper_runtime.mlx_whisper, "transcribe", transcribe)
    result = whisper_runtime.run_whisper_transcription(np.ones(16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary="Jira")

    assert ["initial_prompt" in kwargs for kwargs in calls] == [True, False]
    assert result["text"] == "Проверь проект. Затем открой задачу."
    assert result["dictionary_original_text"] == raw


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Сначала проверь задачу. Затем открой лог затем открой лог и исправь ошибку.", True),
        ("Сначала проверь задачу. Затем открой лог и исправь ошибку.", False),
        ("Да да, это правильно.", False),
    ],
)
def test_internal_repeat_detector_ignores_single_words(text, expected):
    """Детектор видит срединный цикл и не трогает обычные короткие повторы."""
    assert has_adjacent_repeated_passage(text) is expected


def test_mlx_high_compression_segment_retries_without_dictionary(monkeypatch):
    """Метрика сегмента ловит зацикливание, даже если слова различаются."""
    calls: list[bool] = []

    def transcribe(_audio, **kwargs):
        prompted = "initial_prompt" in kwargs
        calls.append(prompted)
        return {
            "text": "Проверь текущий проект." if prompted else "Проверь проект.",
            "segments": [{"compression_ratio": 2.5 if prompted else 1.2}],
        }

    monkeypatch.setattr(whisper_runtime.mlx_whisper, "transcribe", transcribe)
    result = whisper_runtime.run_whisper_transcription(np.ones(16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary="Jira")
    assert calls == [True, False]
    assert result["dictionary_original_text"] == "Проверь текущий проект."


def test_mlx_clean_dictionary_result_does_not_retry(monkeypatch):
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        whisper_runtime.mlx_whisper,
        "transcribe",
        lambda _audio, **kwargs: capture_call(calls, kwargs, {"text": "Проверь проект и открой задачу.", "segments": []}),
    )
    result = whisper_runtime.run_whisper_transcription(np.ones(16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary="Jira")
    assert len(calls) == 1
    assert "dictionary_original_text" not in result


@pytest.mark.parametrize("fallback", ["", "Снова один и тот же текст. Снова один и тот же текст."])
def test_mlx_bad_retry_preserves_original(monkeypatch, fallback):
    raw = "Проверь проект. Проверь проект."
    monkeypatch.setattr(
        whisper_runtime.mlx_whisper,
        "transcribe",
        lambda _audio, **kwargs: {"text": raw if "initial_prompt" in kwargs else fallback, "segments": []},
    )
    result = whisper_runtime.run_whisper_transcription(np.ones(16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary="Jira")
    assert result["text"] == raw
    assert "dictionary_original_text" not in result


def test_mlx_retry_keeps_original_when_backend_raises(monkeypatch):
    raw = "Проверь проект. Проверь проект."

    def transcribe(_audio, **kwargs):
        if "initial_prompt" not in kwargs:
            raise RuntimeError("ошибка повторного прохода")
        return {"text": raw, "segments": []}

    monkeypatch.setattr(whisper_runtime.mlx_whisper, "transcribe", transcribe)
    result = whisper_runtime.run_whisper_transcription(np.ones(16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary="Jira")
    assert result["text"] == raw


def test_mlx_retry_uses_same_audio_chunks(monkeypatch):
    calls: list[tuple[int, bool]] = []

    def transcribe(audio, **kwargs):
        prompted = "initial_prompt" in kwargs
        calls.append((len(audio), prompted))
        phrase = "Повторите это предложение." if len(audio) > 16000 else "Откройте новую задачу."
        return {"text": f"{phrase} {phrase}" if prompted else phrase, "segments": []}

    monkeypatch.setattr(whisper_runtime.mlx_whisper, "transcribe", transcribe)
    result = whisper_runtime.run_whisper_transcription(np.ones(31 * 16000), Config.DEFAULT_MODEL_NAME, "ru", dictionary="Jira")
    assert calls == [(480000, True), (16000, True), (480000, False), (16000, False)]
    assert result["text"] == "Повторите это предложение. Откройте новую задачу."


def test_mlx_progress_bar_uses_thread_lock_without_semaphore(monkeypatch):
    from multiprocessing import resource_tracker

    registrations: list[str] = []
    original_register = resource_tracker.register

    def register(name, resource_type):
        registrations.append(resource_type)
        return original_register(name, resource_type)

    monkeypatch.setattr(resource_tracker, "register", register)
    whisper_runtime.configure_tqdm_thread_lock()
    with whisper_runtime.tqdm(total=1, disable=True) as progress:
        progress.update(1)
    assert "semaphore" not in registrations


def test_seed_resource_is_packaged(monkeypatch):
    from tests.test_setup_unit import load_setup_module

    _, kwargs = load_setup_module(monkeypatch, ["setup.py"])
    assert "asr_dictionary.txt" in kwargs["package_data"]["src.infrastructure"]
    assert Path(dictionary_module.__file__).with_name("asr_dictionary.txt").is_file()
