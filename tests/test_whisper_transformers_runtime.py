"""Сценарии локального распознавания Transformers Whisper."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from src.domain.constants import Config
from src.infrastructure import whisper_transformers_runtime as runtime


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch):
    """Не оставляет модели в памяти между тестовыми сценариями."""
    monkeypatch.setattr(runtime, "_MODEL_CACHE", {})


def install_runtime(monkeypatch, *, mps_available=True, macos14=True, texts=(" Привет ",), prompt_tokens=4):
    """Подменяет загрузку и инференс, сохраняя аудио и параметры вызовов."""
    calls = SimpleNamespace(loads=[], chunks=[], generation=[], transfers=[], cleanup=[], prompts=[])

    class FakeTensor:
        def to(self, *, device, dtype=None):
            calls.transfers.append((device, dtype))
            return self

    class FakePromptTensor(FakeTensor):
        def __len__(self):
            return prompt_tokens + 1

    class FakeProcessor:
        tokenizer = SimpleNamespace(
            all_special_ids=[50257, 50258, 50263, 50360],
            timestamp_ids=lambda: [50364],
        )

        def get_prompt_ids(self, text, *, return_tensors):
            calls.prompts.append((text, return_tensors))
            return FakePromptTensor()

        def __call__(self, audio, **kwargs):
            calls.chunks.append((audio.copy(), kwargs))
            return SimpleNamespace(input_features=FakeTensor(), attention_mask=FakeTensor())

        def batch_decode(self, ids, *, skip_special_tokens):
            assert skip_special_tokens is True
            assert ids == [[50258, 50263, 50360, *([50364] if calls.generation[-1]["return_timestamps"] else []), 10, 20, 50257]]
            return [texts[(len(calls.generation) - 1) % len(texts)]]

    class FakeModel:
        config = SimpleNamespace(max_target_positions=448)

        def to(self, device):
            calls.transfers.append((device, "model"))
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls.generation.append(kwargs)
            tokens = [50258, 50263, 50360, *([50364] if kwargs["return_timestamps"] else []), 10, 20, 50257]
            return SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: [tokens]))

    def load(kind, repo, **kwargs):
        calls.loads.append((kind, repo, kwargs))
        return FakeModel() if kind == "model" else FakeProcessor()

    fake_transformers = SimpleNamespace(
        WhisperForConditionalGeneration=SimpleNamespace(from_pretrained=lambda repo, **kwargs: load("model", repo, **kwargs)),
        AutoProcessor=SimpleNamespace(from_pretrained=lambda repo, **kwargs: load("processor", repo, **kwargs)),
    )
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps_available, is_macos_or_newer=lambda *_args: macos14)),
        mps=SimpleNamespace(empty_cache=lambda: calls.cleanup.append("mps")),
        float16="float16",
        float32="float32",
        bfloat16="bfloat16",
        inference_mode=nullcontext,
    )
    monkeypatch.setattr(runtime, "import_module", lambda name: {"torch": fake_torch, "transformers": fake_transformers}[name])
    monkeypatch.setattr(runtime, "_resolve_model_snapshot", lambda preset: f"/cache/{preset.revision}")
    return calls


@pytest.mark.parametrize("model", [Config.WHISPER_RUSSIAN_MODEL_REPO, Config.NOESIS_WHISPER_MODEL_REPO, Config.OPENAI_WHISPER_MODEL_REPO])
def test_preloading_reuses_runtime_for_first_transcription(monkeypatch, model):
    """Выбор модели загружает веса без распознавания; первая диктовка использует те же веса."""
    calls = install_runtime(monkeypatch)
    runtime.prepare_transformers_whisper_model(model)
    runtime.prepare_transformers_whisper_model(model)
    assert len(calls.loads) == 2
    assert calls.generation == []
    assert calls.chunks == []

    result = runtime.run_transformers_whisper_transcription(np.ones(16000), model, "ru")

    assert result["text"] == "Привет"
    assert len(calls.loads) == 2
    assert len(calls.generation) == 1


@pytest.mark.parametrize("model", [Config.WHISPER_RUSSIAN_MODEL_REPO, Config.NOESIS_WHISPER_MODEL_REPO, Config.OPENAI_WHISPER_MODEL_REPO])
def test_dictionary_prompt_ids_reach_every_chunk_on_selected_device(monkeypatch, model):
    calls = install_runtime(monkeypatch, prompt_tokens=223)
    result = runtime.run_transformers_whisper_transcription(np.ones(61 * 16000), model, "ru", dictionary=" Jira, MCP ")
    assert calls.prompts == [("Jira, MCP", "pt")]
    assert ("mps", None) in calls.transfers
    assert len(calls.generation) == 3
    assert all(call["prompt_ids"] is calls.generation[0]["prompt_ids"] for call in calls.generation)
    assert all(call["condition_on_prev_tokens"] is False for call in calls.generation)
    assert all(call["max_length"] == 448 and call["max_new_tokens"] is None for call in calls.generation)
    assert result["text"] == "Привет Привет Привет"
    assert result["total_tokens"] == 6


def test_transformers_final_tokenizer_guard_keeps_transcription_on_overflow(monkeypatch):
    calls = install_runtime(monkeypatch, prompt_tokens=224)
    result = runtime.run_transformers_whisper_transcription(
        np.ones(16000), Config.WHISPER_RUSSIAN_MODEL_REPO, "ru", dictionary="Слишком длинный словарь",
    )
    assert "prompt_ids" not in calls.generation[0]
    assert "dictionary_warning" in result
    assert result["text"] == "Привет"


@pytest.mark.parametrize(("model", "revision"), [
    (Config.WHISPER_RUSSIAN_MODEL_REPO, Config.WHISPER_RUSSIAN_REVISION),
    (Config.OPENAI_WHISPER_MODEL_REPO, Config.OPENAI_WHISPER_REVISION),
])
@pytest.mark.parametrize(("mps_available", "device", "dtype"), [(True, "mps", "float16"), (False, "cpu", "float32")])
def test_local_loader_uses_pinned_safetensors_and_available_device(monkeypatch, mps_available, device, dtype, model, revision):
    """На Apple Silicon выбирается MPS/FP16, без MPS доступен CPU/FP32."""
    calls = install_runtime(monkeypatch, mps_available=mps_available)

    result = runtime.run_transformers_whisper_transcription(np.ones(16000), model, "ru")

    assert result["text"] == "Привет"
    assert result["total_tokens"] == 2
    loads = {kind: (repo, kwargs) for kind, repo, kwargs in calls.loads}
    assert loads["model"] == (
        f"/cache/{revision}",
        {
            "local_files_only": True,
            "dtype": dtype,
            "use_safetensors": True,
            "attn_implementation": "sdpa",
        },
    )
    assert loads["processor"] == (
        f"/cache/{revision}",
        {"local_files_only": True},
    )
    assert (device, "model") in calls.transfers
    assert (device, dtype) in calls.transfers
    assert (device, None) in calls.transfers
    assert calls.generation[0]["language"] == "ru"
    assert calls.generation[0]["task"] == "transcribe"
    assert calls.generation[0]["do_sample"] is False
    assert calls.generation[0]["num_beams"] == 5
    assert calls.generation[0]["return_timestamps"] is (model == Config.OPENAI_WHISPER_MODEL_REPO)
    assert calls.generation[0]["max_length"] == 448


@pytest.mark.parametrize("model_repo", [
    Config.WHISPER_RUSSIAN_MODEL_REPO, Config.NOESIS_WHISPER_MODEL_REPO, Config.OPENAI_WHISPER_MODEL_REPO,
])
@pytest.mark.parametrize("sample_count", [16000, 480000, 480123, 960000])
def test_all_audio_reaches_model_including_tail(monkeypatch, sample_count, model_repo):
    """Записи на границе 30 секунд и длиннее сохраняют все входные сэмплы."""
    calls = install_runtime(monkeypatch, texts=("первая часть", "хвост"))
    audio = np.arange(sample_count, dtype=np.float64)

    result = runtime.run_transformers_whisper_transcription(audio, model_repo, "ru")

    np.testing.assert_array_equal(np.concatenate([chunk for chunk, _kwargs in calls.chunks]), audio.astype(np.float32))
    assert all(chunk.dtype == np.float32 and chunk.flags.c_contiguous for chunk, _kwargs in calls.chunks)
    assert all(len(chunk) <= 480000 for chunk, _kwargs in calls.chunks)
    assert all(
        kwargs == {"sampling_rate": 16000, "return_tensors": "pt", "return_attention_mask": True}
        for _chunk, kwargs in calls.chunks
    )
    assert result["text"] == ("первая часть" if sample_count <= 480000 else "первая часть хвост")
    assert result["segments"][0]["start"] == 0
    assert result["segments"][-1]["end"] == sample_count / 16000
    assert result["total_tokens"] == 2 * len(calls.chunks)
    if sample_count > 480000:
        assert result["segments"][1]["start"] == 30


@pytest.mark.parametrize("language", [None, "ru", "ru-RU", "russian", "en"])
def test_russian_preset_uses_russian_prompt(monkeypatch, language):
    """Автоязык и ранее выбранный английский не переключают русскую модель на перевод."""
    calls = install_runtime(monkeypatch)
    result = runtime.run_transformers_whisper_transcription(np.ones(100), Config.WHISPER_RUSSIAN_MODEL_REPO, language)
    assert result["language"] == "ru"
    assert calls.generation[0]["language"] == "ru"


def test_empty_audio_does_not_import_or_load_model(monkeypatch):
    """Пустая запись не запускает скачивание весов и импорт PyTorch."""
    monkeypatch.setattr(runtime, "import_module", lambda _name: pytest.fail("Пустое аудио не требует runtime"))
    result = runtime.run_transformers_whisper_transcription([], Config.WHISPER_RUSSIAN_MODEL_REPO, None)
    assert result == {"text": "", "language": "ru", "segments": [], "total_tokens": 0}


def test_blank_chunk_does_not_add_separator_to_text(monkeypatch):
    """Пустой результат части не добавляет лишние пробелы в диктовку."""
    install_runtime(monkeypatch, texts=(" ", "хвост"))
    result = runtime.run_transformers_whisper_transcription(np.ones(480123), Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")
    assert result["text"] == "хвост"


@pytest.mark.parametrize("mps_available", [True, False])
def test_reuses_model_and_reloads_after_release(monkeypatch, mps_available):
    """Модель кэшируется между диктовками и выгружается перед переходом на другой backend."""
    calls = install_runtime(monkeypatch, mps_available=mps_available)
    for _ in range(2):
        runtime.run_transformers_whisper_transcription(np.ones(100), Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")
    assert len(calls.loads) == 2

    runtime.release_transformers_whisper_runtime()
    runtime.release_transformers_whisper_runtime()
    assert runtime._MODEL_CACHE == {}
    assert calls.cleanup == (["mps"] if mps_available else [])

    runtime.run_transformers_whisper_transcription(np.ones(100), Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")
    assert len(calls.loads) == 4


def test_missing_dependencies_can_be_retried(monkeypatch):
    """Ошибка загрузки не отравляет кэш и не блокирует следующую диктовку."""
    def unavailable(_name):
        raise ImportError("Нет PyTorch")

    monkeypatch.setattr(runtime, "import_module", unavailable)
    with pytest.raises(RuntimeError, match="uv sync --dev"):
        runtime.run_transformers_whisper_transcription(np.ones(100), Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")
    assert runtime._MODEL_CACHE == {}

    install_runtime(monkeypatch)
    assert runtime.run_transformers_whisper_transcription(np.ones(100), Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")["text"] == "Привет"


@pytest.mark.parametrize(
    ("mps_available", "macos14", "device", "dtype"),
    [(True, True, "mps", "bfloat16"), (True, False, "mps", "float16"), (False, True, "cpu", "float32")],
)
def test_noesis_loader_uses_bf16_with_compatible_fallbacks(monkeypatch, mps_available, macos14, device, dtype):
    """NOESIS сохраняет BF16 на MPS/macOS 14+, с FP16 на старой macOS и FP32 на CPU."""
    calls = install_runtime(monkeypatch, mps_available=mps_available, macos14=macos14)
    result = runtime.run_transformers_whisper_transcription(np.ones(16000), Config.NOESIS_WHISPER_MODEL_REPO, "en")
    assert result["language"] == "en"
    assert calls.loads == [
        ("processor", f"/cache/{Config.NOESIS_WHISPER_REVISION}", {"local_files_only": True}),
        (
            "model",
            f"/cache/{Config.NOESIS_WHISPER_REVISION}",
            {"local_files_only": True, "dtype": dtype, "use_safetensors": True, "attn_implementation": "sdpa"},
        ),
    ]
    assert (device, dtype) in calls.transfers
    assert calls.generation[0]["task"] == "transcribe"
    assert calls.generation[0]["num_beams"] == 5
    assert calls.generation[0]["do_sample"] is False
    assert calls.generation[0]["return_timestamps"] is False
    assert calls.generation[0]["max_length"] == 448


@pytest.mark.parametrize(("language", "expected"), [(None, None), ("", None), ("ru", "ru"), ("EN_us", "en"), ("ja", "ja")])
@pytest.mark.parametrize("model", [Config.NOESIS_WHISPER_MODEL_REPO, Config.OPENAI_WHISPER_MODEL_REPO])
def test_multilingual_preserves_selected_language_or_auto_detection(monkeypatch, language, expected, model):
    """Многоязычный Whisper получает выбранный язык или автоматический режим."""
    calls = install_runtime(monkeypatch)
    result = runtime.run_transformers_whisper_transcription(np.ones(100), model, language)
    assert calls.generation[0]["language"] == expected
    assert result["language"] == expected


def test_noesis_empty_audio_keeps_auto_language_without_loading(monkeypatch):
    """Пустая запись NOESIS не вызывает загрузку или фиктивное определение языка."""
    monkeypatch.setattr(runtime, "import_module", lambda _name: pytest.fail("Пустое аудио не требует runtime"))
    result = runtime.run_transformers_whisper_transcription([], Config.NOESIS_WHISPER_MODEL_REPO, None)
    assert result == {"text": "", "language": None, "segments": [], "total_tokens": 0}


def test_switching_between_whisper_presets_releases_previous_weights(monkeypatch):
    """NOESIS и русская модель используют собственные веса, без двух тяжёлых моделей в кэше."""
    calls = install_runtime(monkeypatch)
    audio = np.ones(100)
    runtime.run_transformers_whisper_transcription(audio, Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")
    runtime.run_transformers_whisper_transcription(audio, Config.NOESIS_WHISPER_MODEL_REPO.upper(), "en")
    assert list(runtime._MODEL_CACHE) == [Config.NOESIS_WHISPER_MODEL_REPO]
    assert calls.cleanup == ["mps"]
    runtime.run_transformers_whisper_transcription(audio, Config.NOESIS_WHISPER_MODEL_REPO, "en")
    assert len(calls.loads) == 4
    runtime.run_transformers_whisper_transcription(audio, Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")
    assert list(runtime._MODEL_CACHE) == [Config.WHISPER_RUSSIAN_MODEL_REPO]
    assert len(calls.loads) == 6
    assert calls.cleanup == ["mps", "mps"]


def test_failed_switch_does_not_keep_previous_checkpoint(monkeypatch):
    """После ошибки новой загрузки повторная попытка загружает именно выбранную модель."""
    install_runtime(monkeypatch)
    audio = np.ones(100)
    runtime.run_transformers_whisper_transcription(audio, Config.WHISPER_RUSSIAN_MODEL_REPO, "ru")

    def failed_load(_model_name):
        raise OSError("Загрузка прервана")

    with monkeypatch.context() as patch:
        patch.setattr(runtime, "load_transformers_whisper_runtime", failed_load)
        with pytest.raises(OSError, match="Загрузка прервана"):
            runtime.run_transformers_whisper_transcription(audio, Config.NOESIS_WHISPER_MODEL_REPO, "en")
    assert not runtime._MODEL_CACHE
    result = runtime.run_transformers_whisper_transcription(audio, Config.NOESIS_WHISPER_MODEL_REPO, "en")
    assert result["language"] == "en"
    assert list(runtime._MODEL_CACHE) == [Config.NOESIS_WHISPER_MODEL_REPO]


def create_snapshot(path, *, sharded=False):
    import json

    path.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        (path / name).write_text("{}")
    if sharded:
        index = {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}
        (path / "model.safetensors.index.json").write_text(json.dumps(index))
        (path / "model-1.safetensors").touch()
        (path / "model-2.safetensors").touch()
    else:
        (path / "model.safetensors").touch()
    return path


@pytest.mark.parametrize("sharded", [True, False])
def test_cached_snapshot_is_reused_without_online_lookup(monkeypatch, tmp_path, sharded):
    cached = create_snapshot(tmp_path / "snapshot", sharded=sharded)
    calls = []

    def snapshot_download(repo, **kwargs):
        calls.append((repo, kwargs))
        assert kwargs.get("local_files_only") is True, "Повторный запуск не должен обращаться к сети"
        return str(cached)

    monkeypatch.setattr(runtime, "snapshot_download", snapshot_download)
    preset = runtime._MODEL_PRESETS[Config.WHISPER_RUSSIAN_MODEL_REPO.lower()]
    assert runtime._resolve_model_snapshot(preset) == str(cached)
    assert calls == [(preset.repo, {"revision": preset.revision, "local_files_only": True})]


@pytest.mark.parametrize("missing", ["model.safetensors", "vocab.json", "preprocessor_config.json"])
def test_incomplete_snapshot_downloads_only_missing_files(monkeypatch, tmp_path, missing):
    cached = create_snapshot(tmp_path / "snapshot")
    (cached / missing).unlink()
    calls = []

    def snapshot_download(repo, **kwargs):
        calls.append(kwargs)
        if not kwargs.get("local_files_only"):
            (cached / missing).touch()
        return str(cached)

    monkeypatch.setattr(runtime, "snapshot_download", snapshot_download)
    preset = runtime._MODEL_PRESETS[Config.WHISPER_RUSSIAN_MODEL_REPO.lower()]
    assert runtime._resolve_model_snapshot(preset) == str(cached)
    assert calls[0] == {"revision": preset.revision, "local_files_only": True}
    assert calls[1] == {"revision": preset.revision, "allow_patterns": list(runtime._SNAPSHOT_FILES)}


def test_uncached_snapshot_downloads_pinned_revision(monkeypatch, tmp_path):
    cached = create_snapshot(tmp_path / "snapshot")
    calls = []

    def snapshot_download(repo, **kwargs):
        calls.append((repo, kwargs))
        if kwargs.get("local_files_only"):
            raise runtime.LocalEntryNotFoundError("Кэш отсутствует")
        return str(cached)

    monkeypatch.setattr(runtime, "snapshot_download", snapshot_download)
    preset = runtime._MODEL_PRESETS[Config.NOESIS_WHISPER_MODEL_REPO.lower()]
    assert runtime._resolve_model_snapshot(preset) == str(cached)
    assert all(repo == preset.repo and kwargs["revision"] == preset.revision for repo, kwargs in calls)


def test_missing_shard_and_invalid_index_are_not_complete_cache(tmp_path):
    cached = create_snapshot(tmp_path / "snapshot", sharded=True)
    (cached / "model-2.safetensors").unlink()
    assert not runtime._complete_snapshot(cached)
    (cached / "model.safetensors.index.json").write_text("не JSON")
    assert not runtime._complete_snapshot(cached)


def test_download_failure_does_not_start_loading_partial_model(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "snapshot_download", lambda *args, **kwargs: str(tmp_path))
    preset = runtime._MODEL_PRESETS[Config.WHISPER_RUSSIAN_MODEL_REPO.lower()]
    with pytest.raises(RuntimeError, match="не хватает файлов"):
        runtime._resolve_model_snapshot(preset)


def test_snapshot_download_excludes_duplicate_weight_formats():
    """Загружаются обычные Safetensors, без дополнительных FP32-копий и других форматов."""
    from fnmatch import fnmatch

    filenames = [
        "model.safetensors", "model-00001-of-00002.safetensors",
        "model.fp32-00001-of-00002.safetensors", "pytorch_model.bin", "flax_model.msgpack",
    ]
    selected = [name for name in filenames if any(fnmatch(name, pattern) for pattern in runtime._SNAPSHOT_FILES)]
    assert selected == filenames[:2]


def test_openai_dictionary_uses_timestamps_without_counting_them_as_text(monkeypatch):
    """Диктовка со словарём использует временные метки; статистика считает только текст."""
    calls = install_runtime(monkeypatch, texts=("Ты про нашего агента?",))
    result = runtime.run_transformers_whisper_transcription(
        np.ones(6 * 16000), Config.OPENAI_WHISPER_MODEL_REPO, "ru", dictionary="Codev, MCP",
    )
    assert len(calls.generation) == 1
    assert calls.generation[0]["return_timestamps"] is True
    assert calls.generation[0]["num_beams"] == 5
    assert "prompt_ids" in calls.generation[0]
    assert result["text"] == "Ты про нашего агента?"
    assert result["total_tokens"] == 2
    assert result["segments"][0]["tokens"] == 2
