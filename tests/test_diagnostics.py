"""Тесты изолированного диагностического блока приложения."""

import json
import logging
import os

import numpy as np
import pytest
from src.domain.constants import Config
from src.domain.transcription import looks_like_hallucination
from src.infrastructure.persistence import diagnostics as diagnostics_module


def make_audio(seconds=1.0, amplitude=0.01):
    """Создает искусственный аудиосигнал заданной длины и амплитуды."""
    samples = int(16000 * seconds)
    return np.full(samples, amplitude, dtype=np.float32)


def test_build_audio_diagnostics_contains_expected_fields(app_module):
    """DiagnosticsStore должен собирать компактную сводку по аудио."""
    diagnostics_store = app_module.DiagnosticsStore(enabled=False)

    diagnostics = diagnostics_store.build_audio_diagnostics(make_audio(seconds=2.0, amplitude=0.02), "ru")

    assert diagnostics["language"] == "ru"
    assert diagnostics["duration_seconds"] == 2.0
    assert diagnostics["sample_rate"] == 16000
    assert diagnostics["samples"] == 32000


def test_disabled_diagnostics_do_not_write_files(app_module, tmp_path):
    """При disabled=False диагностический блок не должен писать файлы."""
    diagnostics_store = app_module.DiagnosticsStore(root_dir=tmp_path, enabled=False)

    wav_path = diagnostics_store.save_audio_recording("sample", make_audio(), {"ok": True})
    result_path = diagnostics_store.save_transcription_artifacts("sample", {"ok": True}, text="Привет")

    assert wav_path is None
    assert result_path is None
    assert not (tmp_path / "recordings").exists()
    assert not (tmp_path / "transcriptions").exists()


def test_enabled_diagnostics_write_audio_and_transcription_files(app_module, tmp_path):
    """При включенной диагностике должны сохраняться аудио и результаты распознавания."""
    diagnostics_store = app_module.DiagnosticsStore(root_dir=tmp_path, enabled=True)
    diagnostics = diagnostics_store.build_audio_diagnostics(make_audio(), "ru")

    wav_path = diagnostics_store.save_audio_recording("sample", make_audio(), diagnostics)
    result_path = diagnostics_store.save_transcription_artifacts(
        "sample",
        diagnostics,
        result={"text": "Привет"},
        text="Привет",
    )

    assert wav_path == tmp_path / "recordings" / "sample.wav"
    assert result_path == tmp_path / "transcriptions" / "sample.json"
    assert (tmp_path / "recordings" / "sample.json").exists()
    assert (tmp_path / "transcriptions" / "sample.txt").read_text(encoding="utf-8") == "Привет"


def test_save_recording_artifacts_writes_raw_final_and_metadata(app_module, tmp_path):
    """DiagnosticsStore должен сохранять raw/final WAV и общий JSON для записи."""
    diagnostics_store = app_module.DiagnosticsStore(root_dir=tmp_path, enabled=True)
    recorded = app_module.RecordedAudio(
        samples=np.zeros(48000, dtype=np.float32),
        sample_rate=48000,
        channels=1,
        sample_format="float32",
        device_index=0,
        device_name="Built-in Microphone",
        profile_name=Config.AUDIO_PROFILE_MACBOOK_BUILTIN_HIGH_QUALITY,
    )
    preprocessed = app_module.PreprocessedAudio(
        audio=np.zeros(16000, dtype=np.float32),
        sample_rate=16000,
        speech_detected=True,
        duration_s=1.0,
        speech_duration_s=0.5,
        diagnostics={"profile_name": Config.AUDIO_PROFILE_MACBOOK_BUILTIN_HIGH_QUALITY},
    )

    paths = diagnostics_store.save_recording_artifacts(
        "sample",
        recorded,
        preprocessed,
        {"profile_name": Config.AUDIO_PROFILE_MACBOOK_BUILTIN_HIGH_QUALITY},
    )

    assert paths is not None
    assert (tmp_path / "recordings" / "sample.raw.wav").exists()
    assert (tmp_path / "recordings" / "sample.final.wav").exists()
    metadata = json.loads((tmp_path / "recordings" / "sample.json").read_text(encoding="utf-8"))
    assert metadata["profile_name"] == Config.AUDIO_PROFILE_MACBOOK_BUILTIN_HIGH_QUALITY


def test_recording_artifacts_are_not_cleaned_by_default(app_module, tmp_path, monkeypatch):
    """По умолчанию WAV-артефакты должны храниться бессрочно."""
    diagnostics_store = app_module.DiagnosticsStore(root_dir=tmp_path, enabled=True, retention_seconds=1)
    recordings_dir = tmp_path / "recordings"
    recordings_dir.mkdir(parents=True)
    old_wav = recordings_dir / "old.raw.wav"
    old_wav.write_bytes(b"old")
    stale_time = 2_000_000.0
    current_time = stale_time + 10
    os.utime(old_wav, (stale_time, stale_time))
    monkeypatch.setattr(diagnostics_module.time, "time", lambda: current_time)

    diagnostics_store.save_audio_recording("fresh", make_audio(), {"ok": True})

    assert old_wav.exists()


def test_recording_artifact_cleanup_can_be_enabled(app_module, tmp_path, monkeypatch):
    """Если автоочистка включена, старые WAV-артефакты удаляются при следующем сохранении."""
    diagnostics_store = app_module.DiagnosticsStore(
        root_dir=tmp_path,
        enabled=True,
        retention_seconds=1,
        recording_artifact_cleanup_enabled=True,
    )
    recordings_dir = tmp_path / "recordings"
    recordings_dir.mkdir(parents=True)
    old_wav = recordings_dir / "old.raw.wav"
    old_wav.write_bytes(b"old")
    stale_time = 2_000_000.0
    current_time = stale_time + 10
    os.utime(old_wav, (stale_time, stale_time))
    monkeypatch.setattr(diagnostics_module.time, "time", lambda: current_time)

    diagnostics_store.save_audio_recording("fresh", make_audio(), {"ok": True})

    assert not old_wav.exists()


def test_diagnostics_retention_removes_files_older_than_24_hours(app_module, tmp_path):
    """DiagnosticsStore должен удалять артефакты старше 24 часов."""
    diagnostics_store = app_module.DiagnosticsStore(root_dir=tmp_path, enabled=True, retention_seconds=24 * 60 * 60)
    transcriptions_dir = tmp_path / "transcriptions"
    transcriptions_dir.mkdir(parents=True)
    old_json = transcriptions_dir / "old.json"
    old_txt = transcriptions_dir / "old.txt"
    old_json.write_text("{}", encoding="utf-8")
    old_txt.write_text("old", encoding="utf-8")

    stale_time = 2_000_000.0
    current_time = stale_time + (24 * 60 * 60) + 10
    fresh_time = current_time - 5
    os.utime(old_json, (stale_time, stale_time))
    os.utime(old_txt, (stale_time, stale_time))

    diagnostics_store.save_transcription_artifacts("fresh", {"ok": True}, text="fresh")
    fresh_json = transcriptions_dir / "fresh.json"
    fresh_txt = transcriptions_dir / "fresh.txt"
    os.utime(fresh_json, (fresh_time, fresh_time))
    os.utime(fresh_txt, (fresh_time, fresh_time))

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(diagnostics_module.logging, "time", __import__("time"))  # type: ignore[attr-defined]
    monkeypatch.setattr(diagnostics_module.time, "time", lambda: current_time)  # type: ignore[attr-defined]
    diagnostics_store._cleanup_directory(transcriptions_dir)
    monkeypatch.undo()

    assert not old_json.exists()
    assert not old_txt.exists()
    assert fresh_json.exists()
    assert fresh_txt.exists()


def test_diagnostics_payload_serializes_result(app_module, tmp_path):
    """JSON-представление диагностики должно включать текст и result payload."""
    diagnostics_store = app_module.DiagnosticsStore(root_dir=tmp_path, enabled=True)

    result_path = diagnostics_store.save_transcription_artifacts(
        "sample",
        {"language": "ru"},
        result={"text": "Готово", "segments": []},
        text="Готово",
    )

    payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert payload["text"] == "Готово"
    assert payload["result"]["segments"] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("thank you", True),
        (" Thank You. ", True),
        ("Продолжение следует...", True),
        ("Спасибо за просмотр! 👍", True),
        ("  THANKS\nFOR\tWATCHING!!!  ", True),
        ("Ｔｈａｎｋ ｙｏｕ！", True),
        ("Thank you. THANK YOU! Thank you...", True),
        ("Subtitles by the Amara.org community.", True),
        ("Подписывайтесь на мой канал!", True),
        ("✔️ Follow me on social media to get notifications of all my latest updates. Thank you! 😉👍", True),
        ("Спасибо за просмотр отчёта, завтра обсудим детали.", False),
        ("Вставь в пример слова «thank you».", False),
        ("Thank you for your help.", False),
        ("Thank you. Дальше обычный текст.", False),
        ("Thank you. Thank", False),
        ("", False),
        ("😉👍 ...", False),
        ("обычный текст", False),
    ],
)
def test_looks_like_hallucination_detects_known_phrases(text, expected):
    """Фильтр галлюцинаций должен распознавать известные шаблоны."""
    assert looks_like_hallucination(text) is expected


def test_max_level_filter_blocks_records_at_and_above_limit():
    """MaxLevelFilter должен пропускать только записи ниже указанного уровня."""
    filter_instance = diagnostics_module.MaxLevelFilter(logging.ERROR)
    debug_record = logging.LogRecord("test", logging.DEBUG, __file__, 1, "debug", (), None)
    error_record = logging.LogRecord("test", logging.ERROR, __file__, 1, "error", (), None)

    assert filter_instance.filter(debug_record) is True
    assert filter_instance.filter(error_record) is False


def test_setup_logging_creates_stdout_and_stderr_handlers(tmp_path, monkeypatch):
    """setup_logging должен настроить консоль и раздельные файловые хендлеры."""
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)

    monkeypatch.setattr(Config, "LOG_DIR", tmp_path)

    diagnostics_module.setup_logging()

    try:
        logger = logging.getLogger("diagnostics-test")
        logger.info("info message")
        logger.error("error message")

        for handler in root_logger.handlers:
            if hasattr(handler, "flush"):
                handler.flush()

        assert len(root_logger.handlers) == 3
        assert (tmp_path / "stdout.log").exists()
        assert (tmp_path / "stderr.log").exists()

        stdout_text = (tmp_path / "stdout.log").read_text(encoding="utf-8")
        stderr_text = (tmp_path / "stderr.log").read_text(encoding="utf-8")

        assert "info message" in stdout_text
        assert "error message" not in stdout_text
        assert "error message" in stderr_text
    finally:
        for handler in root_logger.handlers:
            handler.close()
        root_logger.handlers.clear()
        root_logger.handlers.extend(original_handlers)
