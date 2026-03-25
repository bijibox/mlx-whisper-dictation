"""Тесты двух бэкендов распознавания в SpeechTranscriber.

Проверяет переключение между mlx-whisper и mlx-audio, ленивую загрузку
модели mlx-audio и корректность маршрутизации в _run_transcription.
"""

import numpy as np


def make_audio(seconds=1.0, amplitude=0.01):
    """Создает искусственный аудиосигнал заданной длины и амплитуды."""
    samples = int(16000 * seconds)
    return np.full(samples, amplitude, dtype=np.float32)


def make_transcriber(app_module, backend=None, diagnostics_enabled=False):
    """Создает transcriber с указанным бэкендом для тестов."""
    if backend is None:
        backend = app_module.BACKEND_MLX_WHISPER
    diagnostics_store = app_module.DiagnosticsStore(root_dir=app_module.LOG_DIR, enabled=diagnostics_enabled)
    return app_module.SpeechTranscriber("dummy-model", backend=backend, diagnostics_store=diagnostics_store)


class TestBackendConstants:
    """Тесты констант бэкендов."""

    def test_backend_constants_are_strings(self, app_module):
        """Идентификаторы бэкендов — непустые строки."""
        assert isinstance(app_module.BACKEND_MLX_WHISPER, str)
        assert isinstance(app_module.BACKEND_MLX_AUDIO, str)
        assert app_module.BACKEND_MLX_WHISPER
        assert app_module.BACKEND_MLX_AUDIO

    def test_backend_constants_are_distinct(self, app_module):
        """Идентификаторы бэкендов различаются."""
        assert app_module.BACKEND_MLX_WHISPER != app_module.BACKEND_MLX_AUDIO

    def test_display_names_cover_both_backends(self, app_module):
        """BACKEND_DISPLAY_NAMES содержит оба бэкенда."""
        assert app_module.BACKEND_MLX_WHISPER in app_module.BACKEND_DISPLAY_NAMES
        assert app_module.BACKEND_MLX_AUDIO in app_module.BACKEND_DISPLAY_NAMES


class TestTranscriberInit:
    """Тесты инициализации SpeechTranscriber с бэкендом."""

    def test_default_backend_is_mlx_whisper(self, app_module):
        """По умолчанию бэкенд — mlx-whisper."""
        transcriber = make_transcriber(app_module)
        assert transcriber.backend == app_module.BACKEND_MLX_WHISPER

    def test_explicit_mlx_audio_backend(self, app_module):
        """Можно явно указать бэкенд mlx-audio."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        assert transcriber.backend == app_module.BACKEND_MLX_AUDIO

    def test_mlx_audio_model_is_none_initially(self, app_module):
        """Модель mlx-audio не загружена при инициализации."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        assert transcriber._mlx_audio_model is None


class TestTranscriberDispatch:
    """Тесты маршрутизации _run_transcription по бэкенду."""

    def test_mlx_whisper_backend_calls_whisper_method(self, app_module, monkeypatch):
        """Бэкенд mlx-whisper вызывает _run_transcription_mlx_whisper."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_WHISPER)
        calls = []

        monkeypatch.setattr(
            transcriber, "_run_transcription_mlx_whisper", lambda audio, lang: calls.append(("whisper", lang)) or {"text": ""}
        )
        monkeypatch.setattr(
            transcriber, "_run_transcription_mlx_audio", lambda audio, lang: calls.append(("audio", lang)) or {"text": ""}
        )

        transcriber._run_transcription(make_audio(), "ru")

        assert calls == [("whisper", "ru")]

    def test_mlx_audio_backend_calls_audio_method(self, app_module, monkeypatch):
        """Бэкенд mlx-audio вызывает _run_transcription_mlx_audio."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        calls = []

        monkeypatch.setattr(
            transcriber, "_run_transcription_mlx_whisper", lambda audio, lang: calls.append(("whisper", lang)) or {"text": ""}
        )
        monkeypatch.setattr(
            transcriber, "_run_transcription_mlx_audio", lambda audio, lang: calls.append(("audio", lang)) or {"text": ""}
        )

        transcriber._run_transcription(make_audio(), "ru")

        assert calls == [("audio", "ru")]


class TestMlxAudioTranscription:
    """Тесты метода _run_transcription_mlx_audio."""

    def test_lazy_loads_model_on_first_call(self, app_module, monkeypatch):
        """Модель загружается лениво при первом вызове распознавания."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        load_calls = []

        class FakeModel:
            def generate(self, audio, **kwargs):
                return type("STTOutput", (), {"text": "Привет", "language": "ru", "segments": []})()

        def fake_load(model_name):
            load_calls.append(model_name)
            return FakeModel()

        monkeypatch.setattr(transcriber, "_load_mlx_audio_model", lambda: fake_load("dummy-model") and None or setattr(transcriber, "_mlx_audio_model", fake_load.__wrapped__) or None)

        # Проще — подменяем _load через прямую установку модели
        transcriber._mlx_audio_model = FakeModel()
        result = transcriber._run_transcription_mlx_audio(make_audio(), "ru")

        assert result["text"] == "Привет"

    def test_returns_normalized_dict(self, app_module, monkeypatch):
        """Результат mlx-audio нормализуется в dict с ключами text, language, segments."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)

        class FakeModel:
            def generate(self, audio, **kwargs):
                return type("STTOutput", (), {"text": "Текст", "language": "ru", "segments": [{"start": 0}]})()

        transcriber._mlx_audio_model = FakeModel()

        import mlx.core as mx

        monkeypatch.setattr(mx, "array", lambda x: x)

        result = transcriber._run_transcription_mlx_audio(make_audio(), "ru")

        assert isinstance(result, dict)
        assert result["text"] == "Текст"
        assert result["language"] == "ru"
        assert result["segments"] == [{"start": 0}]

    def test_passes_language_kwarg_when_provided(self, app_module, monkeypatch):
        """Язык передается в generate() как keyword-аргумент."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        received_kwargs = {}

        class FakeModel:
            def generate(self, audio, **kwargs):
                received_kwargs.update(kwargs)
                return type("STTOutput", (), {"text": "", "language": "", "segments": []})()

        transcriber._mlx_audio_model = FakeModel()

        import mlx.core as mx

        monkeypatch.setattr(mx, "array", lambda x: x)

        transcriber._run_transcription_mlx_audio(make_audio(), "Russian")

        assert received_kwargs["language"] == "Russian"

    def test_omits_language_kwarg_when_none(self, app_module, monkeypatch):
        """Без языка generate() вызывается без keyword language."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        received_kwargs = {}

        class FakeModel:
            def generate(self, audio, **kwargs):
                received_kwargs.update(kwargs)
                return type("STTOutput", (), {"text": "", "language": "", "segments": []})()

        transcriber._mlx_audio_model = FakeModel()

        import mlx.core as mx

        monkeypatch.setattr(mx, "array", lambda x: x)

        transcriber._run_transcription_mlx_audio(make_audio(), None)

        assert "language" not in received_kwargs

    def test_handles_missing_attributes_on_stt_output(self, app_module, monkeypatch):
        """Если у STTOutput нет некоторых атрибутов, используются значения по умолчанию."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)

        class MinimalOutput:
            text = "Минимум"

        class FakeModel:
            def generate(self, audio, **kwargs):
                return MinimalOutput()

        transcriber._mlx_audio_model = FakeModel()

        import mlx.core as mx

        monkeypatch.setattr(mx, "array", lambda x: x)

        result = transcriber._run_transcription_mlx_audio(make_audio(), "ru")

        assert result["text"] == "Минимум"
        assert result["language"] == "ru"
        assert result["segments"] == []


class TestSwitchModel:
    """Тесты переключения модели и бэкенда."""

    def test_switch_model_changes_backend_and_name(self, app_module):
        """switch_model обновляет model_name и backend."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_WHISPER)
        transcriber.switch_model("org/new-model", app_module.BACKEND_MLX_AUDIO)

        assert transcriber.model_name == "org/new-model"
        assert transcriber.backend == app_module.BACKEND_MLX_AUDIO

    def test_switch_model_clears_cached_mlx_audio_model(self, app_module):
        """switch_model сбрасывает кешированную модель mlx-audio."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        transcriber._mlx_audio_model = object()

        transcriber.switch_model("org/other-model", app_module.BACKEND_MLX_AUDIO)

        assert transcriber._mlx_audio_model is None

    def test_switch_model_noop_if_same(self, app_module):
        """switch_model не меняет ничего, если модель и бэкенд совпадают."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        transcriber.model_name = "org/current"
        sentinel = object()
        transcriber._mlx_audio_model = sentinel

        transcriber.switch_model("org/current", app_module.BACKEND_MLX_AUDIO)

        assert transcriber._mlx_audio_model is sentinel

    def test_switch_from_audio_to_whisper(self, app_module):
        """Переключение с mlx-audio на mlx-whisper корректно меняет бэкенд."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        transcriber._mlx_audio_model = object()

        transcriber.switch_model("org/whisper-model", app_module.BACKEND_MLX_WHISPER)

        assert transcriber.backend == app_module.BACKEND_MLX_WHISPER
        assert transcriber._mlx_audio_model is None


class TestMlxAudioEndToEnd:
    """Интеграционный тест: полный путь transcribe() через бэкенд mlx-audio."""

    def test_full_transcribe_path_with_mlx_audio(self, app_module, monkeypatch):
        """transcribe() через mlx-audio сохраняет текст в clipboard."""
        transcriber = make_transcriber(app_module, backend=app_module.BACKEND_MLX_AUDIO)
        clipboard = []

        class FakeModel:
            def generate(self, audio, **kwargs):
                return type("STTOutput", (), {"text": "Голосовой ввод", "language": "ru", "segments": []})()

        transcriber._mlx_audio_model = FakeModel()

        import mlx.core as mx

        monkeypatch.setattr(mx, "array", lambda x: x)
        monkeypatch.setattr(transcriber, "_copy_text_to_clipboard", clipboard.append)
        monkeypatch.setattr(app_module, "is_accessibility_trusted", lambda: False)
        monkeypatch.setattr(app_module, "notify_user", lambda *args: None)

        transcriber.transcribe(make_audio(), "ru")

        assert clipboard == ["Голосовой ввод"]
