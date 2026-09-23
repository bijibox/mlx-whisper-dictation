"""Use case распознавания речи, вставки текста и истории."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from ..domain.ports import SettingsStoreProtocol
    from ..domain.types import AudioDiagnostics, HistoryRecord, TranscriberPreferences

from ..domain.constants import Config
from ..domain.transcription import (
    CapitalizeFirstLetterRule,
    RemoveRepeatedTranscriptRule,
    RemoveTrailingPeriodForSingleSentenceRule,
    TextInputContext,
    TranscriptionPostprocessingRule,
    TranscriptionPostprocessor,
    build_audio_diagnostics,
    extract_transcription_token_count,
    format_dictation_for_context,
    normalize_history_record,
    should_reject_hallucination,
)
from ..domain.types import PreprocessedAudio, RecordedAudio, TranscriberPreferences

LOGGER = logging.getLogger(__name__)


class _DisabledDiagnosticsStore:
    """Null-object для сценариев, где сохранение диагностических файлов отключено."""

    def artifact_stem(self) -> str:
        """Возвращает псевдо-имя диагностической группы."""
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        milliseconds = int((time.time() % 1) * 1000)
        return f"{timestamp}-{milliseconds:03d}"

    def save_audio_recording(
        self,
        stem: str,
        audio_data: npt.NDArray[np.float32],
        diagnostics: AudioDiagnostics | dict[str, Any],
    ) -> None:
        """Игнорирует сохранение WAV-артефактов."""
        return None

    def save_transcription_artifacts(
        self,
        stem: str,
        diagnostics: AudioDiagnostics | dict[str, Any],
        result: Any = None,
        text: str = "",
        error_message: str | None = None,
    ) -> None:
        """Игнорирует сохранение диагностических результатов."""
        return None


def _legacy_preprocess_audio(
    audio_input: Any,
    language: str | None,
    *,
    enable_gain_normalization: bool = True,
) -> PreprocessedAudio:
    """Поддерживает старый ndarray-контракт без infrastructure-preprocessor."""
    if isinstance(audio_input, RecordedAudio):
        raw_audio = np.asarray(audio_input.samples)
        sample_format = audio_input.sample_format
    else:
        raw_audio = np.asarray(audio_input)
        sample_format = "int16" if raw_audio.dtype == np.int16 else "float32"

    if sample_format == "int16" or raw_audio.dtype == np.int16:
        audio = raw_audio.astype(np.float32) / 32768.0
    else:
        audio = raw_audio.astype(np.float32, copy=False)
    audio = np.nan_to_num(audio.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
    diagnostics = dict(build_audio_diagnostics(audio, language))
    diagnostics.update(
        {
            "profile_name": Config.AUDIO_PROFILE_GENERIC,
            "capture_sample_rate": Config.AUDIO_SAMPLE_RATE,
            "capture_format": sample_format,
            "capture_channels": Config.AUDIO_CHANNELS_MONO,
            "final_sample_rate": Config.AUDIO_SAMPLE_RATE,
            "duration_before_preprocessing_s": diagnostics["duration_seconds"],
            "duration_after_preprocessing_s": diagnostics["duration_seconds"],
            "pre_roll_ms": 0,
            "post_roll_ms": 0,
            "clipping_ratio": float(np.mean(np.abs(audio) >= Config.AUDIO_CLIPPING_THRESHOLD)) if len(audio) else 0.0,
            "dc_offset_before": float(np.mean(audio)) if len(audio) else 0.0,
            "dc_offset_after": float(np.mean(audio)) if len(audio) else 0.0,
            "vad_speech_duration_s": None,
            "vad_speech_ratio": None,
            "gain_applied_db": 0.0,
            "resampled": False,
            "skip_asr": False,
            "legacy_preprocessor": True,
        }
    )
    duration_value = diagnostics.get("duration_seconds", 0.0)
    duration_seconds = float(duration_value) if isinstance(duration_value, int | float) else 0.0
    return PreprocessedAudio(
        audio=audio,
        sample_rate=Config.AUDIO_SAMPLE_RATE,
        speech_detected=True,
        duration_s=duration_seconds,
        speech_duration_s=None,
        diagnostics=diagnostics,
    )


class _InMemorySettingsStore:
    """Простейшее in-memory хранилище настроек для fallback-сценариев."""

    def __init__(self) -> None:
        self._values: dict[str, object] = {}

    def load_bool(self, key: str, fallback: bool) -> bool:
        return bool(self._values.get(key, fallback))

    def contains_key(self, key: str) -> bool:
        return key in self._values

    def save_bool(self, key: str, value: bool) -> None:
        self._values[key] = bool(value)

    def load_list(self, key: str) -> list[str]:
        value = self._values.get(key, [])
        return list(value) if isinstance(value, list) else []

    def save_list(self, key: str, value: list[str]) -> None:
        self._values[key] = list(value)

    def load_int(self, key: str, fallback: int) -> int:
        value = self._values.get(key, fallback)
        return value if isinstance(value, int) else fallback

    def save_int(self, key: str, value: int) -> None:
        self._values[key] = int(value)

    def load_str(self, key: str, fallback: str | None = None) -> str | None:
        value = self._values.get(key, fallback)
        return None if value is None else str(value)

    def save_str(self, key: str, value: object) -> None:
        self._values[key] = value

    def load_max_time(self, fallback: int | float | None) -> int | float | None:
        return self._values.get(Config.DEFAULTS_KEY_MAX_TIME, fallback)  # type: ignore[return-value]

    def save_max_time(self, value: int | float | None) -> None:
        self._values[Config.DEFAULTS_KEY_MAX_TIME] = value

    def load_input_device_index(self) -> int | None:
        value = self._values.get(Config.DEFAULTS_KEY_INPUT_DEVICE_INDEX)
        return value if isinstance(value, int) else None

    def load_input_device_name(self) -> str | None:
        value = self._values.get(Config.DEFAULTS_KEY_INPUT_DEVICE_NAME)
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    def save_input_device_index(self, value: int | None) -> None:
        self._values[Config.DEFAULTS_KEY_INPUT_DEVICE_INDEX] = value

    def save_input_device_name(self, value: str | None) -> None:
        if value is None:
            self._values.pop(Config.DEFAULTS_KEY_INPUT_DEVICE_NAME, None)
            return
        normalized = str(value).strip()
        if not normalized:
            self._values.pop(Config.DEFAULTS_KEY_INPUT_DEVICE_NAME, None)
            return
        self._values[Config.DEFAULTS_KEY_INPUT_DEVICE_NAME] = normalized

    def remove_key(self, key: str) -> None:
        self._values.pop(key, None)


def _noop_notify_user(_title: str, _message: str) -> None:
    """Игнорирует системные уведомления в тестовых и headless-сценариях."""
    return None


def _default_accessibility_status() -> bool:
    """Считает Accessibility доступным, если integration-hook не подключён."""
    return True


def _default_input_monitoring_status() -> bool | None:
    """Считает Input Monitoring доступным, если integration-hook не подключён."""
    return True


def _default_accessibility_request() -> bool:
    """Возвращает успешный результат для request-hook по умолчанию."""
    return True


def _default_input_monitoring_request() -> bool | None:
    """Возвращает успешный результат для request-hook по умолчанию."""
    return True


def _noop_permission_warning() -> None:
    """Игнорирует предупреждение о недостающих правах."""
    return None


class TranscriptionUseCases:
    """Распознаёт аудио, вставляет результат и ведёт историю.

    Attributes:
        diagnostics_store: Adapter сохранения диагностических артефактов.
        model_name: Имя или путь к модели MLX Whisper.
        paste_cgevent_enabled: Включён ли метод прямого ввода через CGEvent Unicode.
        paste_ax_enabled: Включён ли метод ввода через Accessibility API.
        paste_clipboard_enabled: Включён ли метод ввода через буфер обмена (Cmd+V).
        history: Список ранее распознанных текстов.
        history_callback: Callback для уведомления UI об изменении истории.
    """

    def __init__(
        self,
        model_name: str,
        settings_store: SettingsStoreProtocol | None = None,
        preferences: TranscriberPreferences | None = None,
        diagnostics_store: Any | None = None,
        audio_preprocessor: Callable[..., PreprocessedAudio] | None = None,
        transcription_runner: Callable[..., dict[str, Any]] | None = None,
        type_text_via_cgevent: Callable[[str], None] | None = None,
        insert_text_via_ax: Callable[[str], None] | None = None,
        send_cmd_v: Callable[[], None] | None = None,
        clipboard_reader: Callable[[], str | None] | None = None,
        clipboard_writer: Callable[[str], None] | None = None,
        history_item_loader: Callable[[], list[Any]] | None = None,
        history_record_saver: Callable[[list[HistoryRecord]], None] | None = None,
        notify_user: Callable[[str, str], None] | None = None,
        is_accessibility_trusted: Callable[[], bool] | None = None,
        get_input_monitoring_status: Callable[[], bool | None] | None = None,
        request_accessibility_permission: Callable[[], bool] | None = None,
        request_input_monitoring_permission: Callable[[], bool | None] | None = None,
        warn_missing_accessibility_permission: Callable[[], None] | None = None,
        warn_missing_input_monitoring_permission: Callable[[], None] | None = None,
        frontmost_application_info: Callable[[], dict[str, str | int] | None] | None = None,
        text_input_context_reader: Callable[[], TextInputContext | None] | None = None,
    ) -> None:
        """Создаёт use case распознавания и вставки.

        Args:
            model_name: Имя модели Hugging Face или локальный путь к модели.
            settings_store: Хранилище пользовательских настроек и флагов runtime.
            preferences: Нормализованные настройки методов вставки и private mode.
            diagnostics_store: Необязательный adapter сохранения диагностических файлов.
            audio_preprocessor: Необязательный runtime-preprocessor записанного аудио.
            transcription_runner: Необязательный runtime-вызов Whisper.
            type_text_via_cgevent: Необязательный runtime-ввод через CGEvent.
            insert_text_via_ax: Необязательный runtime-ввод через Accessibility API.
            send_cmd_v: Необязательный runtime для Cmd+V.
            clipboard_reader: Необязательное чтение системного буфера обмена.
            clipboard_writer: Необязательная запись в системный буфер обмена.
            history_item_loader: Необязательное чтение сырых записей истории.
            history_record_saver: Необязательное сохранение нормализованной истории.
            notify_user: Необязательное системное уведомление для ошибок и fallback.
            is_accessibility_trusted: Необязательная проверка права Accessibility.
            get_input_monitoring_status: Необязательная проверка права Input Monitoring.
            request_accessibility_permission: Необязательный повторный запрос права Accessibility.
            request_input_monitoring_permission: Необязательный повторный запрос права Input Monitoring.
            warn_missing_accessibility_permission: Необязательное предупреждение о недостающем Accessibility.
            warn_missing_input_monitoring_permission: Необязательное предупреждение о недостающем Input Monitoring.
            frontmost_application_info: Необязательное чтение текущего активного приложения.
            text_input_context_reader: Необязательное чтение текста и курсора текущего поля.
        """
        self.settings_store = settings_store or _InMemorySettingsStore()
        self.diagnostics_store = diagnostics_store or _DisabledDiagnosticsStore()
        self._audio_preprocessor = audio_preprocessor or _legacy_preprocess_audio
        self._transcription_runner = transcription_runner
        self._type_text_via_cgevent_runtime = type_text_via_cgevent
        self._insert_text_via_ax_runtime = insert_text_via_ax
        self._send_cmd_v_runtime = send_cmd_v
        self._clipboard_reader = clipboard_reader
        self._clipboard_writer = clipboard_writer
        self._history_item_loader = history_item_loader or (lambda: [])
        self._history_record_saver = history_record_saver or (lambda _records: None)
        self._notify_user_runtime = notify_user or _noop_notify_user
        self._accessibility_status_reader = is_accessibility_trusted or _default_accessibility_status
        self._input_monitoring_status_reader = get_input_monitoring_status or _default_input_monitoring_status
        self._request_accessibility_permission_runtime = request_accessibility_permission or _default_accessibility_request
        self._request_input_monitoring_permission_runtime = (
            request_input_monitoring_permission or _default_input_monitoring_request
        )
        self._warn_missing_accessibility_permission_runtime = (
            warn_missing_accessibility_permission or _noop_permission_warning
        )
        self._warn_missing_input_monitoring_permission_runtime = (
            warn_missing_input_monitoring_permission or _noop_permission_warning
        )
        self._frontmost_application_info_reader = frontmost_application_info
        self._text_input_context_reader = text_input_context_reader
        self.model_name = model_name
        self.preferences = preferences or TranscriberPreferences.from_store(self.settings_store)
        self._sync_diagnostics_cleanup_setting()
        self._history_records: list[HistoryRecord] = []
        self.history: list[str] = []
        self._pending_period_prefix_for_next_dictation = False
        self._sentence_chain_established = False
        self._pending_period_prefix_app_signature: tuple[str, int, str] | None = None
        if not self.private_mode_enabled:
            self._reload_persisted_history()
        self.history_callback: Callable[[], None] | None = None
        self.token_usage_callback: Callable[[], None] | None = None

    @property
    def paste_cgevent_enabled(self) -> bool:
        """Возвращает флаг метода вставки через CGEvent."""
        return self.preferences.paste_cgevent_enabled

    @paste_cgevent_enabled.setter
    def paste_cgevent_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_paste_cgevent_enabled(enabled)

    @property
    def paste_ax_enabled(self) -> bool:
        """Возвращает флаг метода вставки через Accessibility API."""
        return self.preferences.paste_ax_enabled

    @paste_ax_enabled.setter
    def paste_ax_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_paste_ax_enabled(enabled)

    @property
    def paste_clipboard_enabled(self) -> bool:
        """Возвращает флаг метода вставки через буфер обмена."""
        return self.preferences.paste_clipboard_enabled

    @paste_clipboard_enabled.setter
    def paste_clipboard_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_paste_clipboard_enabled(enabled)

    @property
    def remove_repeated_transcript_enabled(self) -> bool:
        """Возвращает флаг удаления полных повторов ASR."""
        return self.preferences.remove_repeated_transcript_enabled

    @remove_repeated_transcript_enabled.setter
    def remove_repeated_transcript_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_remove_repeated_transcript_enabled(enabled)

    @property
    def capitalize_first_letter_enabled(self) -> bool:
        """Возвращает флаг правила заглавной буквы после распознавания."""
        return self.preferences.capitalize_first_letter_enabled

    @capitalize_first_letter_enabled.setter
    def capitalize_first_letter_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_capitalize_first_letter_enabled(enabled)

    @property
    def remove_trailing_period_for_single_sentence_enabled(self) -> bool:
        """Возвращает флаг удаления точки в конце одного предложения."""
        return self.preferences.remove_trailing_period_for_single_sentence_enabled

    @remove_trailing_period_for_single_sentence_enabled.setter
    def remove_trailing_period_for_single_sentence_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_remove_trailing_period_for_single_sentence_enabled(enabled)
        if not self.preferences.remove_trailing_period_for_single_sentence_enabled:
            self._reset_pending_period_prefix_for_next_dictation()

    @property
    def restore_trailing_period_on_next_dictation_enabled(self) -> bool:
        """Возвращает флаг автоточки перед следующей диктовкой."""
        return self.preferences.restore_trailing_period_on_next_dictation_enabled

    @restore_trailing_period_on_next_dictation_enabled.setter
    def restore_trailing_period_on_next_dictation_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_restore_trailing_period_on_next_dictation_enabled(enabled)
        if not self.preferences.restore_trailing_period_on_next_dictation_enabled:
            self._reset_pending_period_prefix_for_next_dictation()

    @property
    def gain_normalization_enabled(self) -> bool:
        """Возвращает флаг бережной нормализации аудио."""
        return self.preferences.gain_normalization_enabled

    @gain_normalization_enabled.setter
    def gain_normalization_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_gain_normalization_enabled(enabled)

    @property
    def audio_artifact_cleanup_enabled(self) -> bool:
        """Возвращает флаг автоочистки WAV-артефактов записи."""
        return self.preferences.audio_artifact_cleanup_enabled

    @audio_artifact_cleanup_enabled.setter
    def audio_artifact_cleanup_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_audio_artifact_cleanup_enabled(enabled)
        self._sync_diagnostics_cleanup_setting()

    def _sync_diagnostics_cleanup_setting(self) -> None:
        """Синхронизирует настройку автоочистки с diagnostics store."""
        setter = getattr(self.diagnostics_store, "set_recording_artifact_cleanup_enabled", None)
        if setter is not None:
            setter(self.preferences.audio_artifact_cleanup_enabled)

    @property
    def llm_clipboard_enabled(self) -> bool:
        """Возвращает флаг использования буфера обмена для LLM."""
        return self.preferences.llm_clipboard_enabled

    @llm_clipboard_enabled.setter
    def llm_clipboard_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_llm_clipboard_enabled(enabled)

    @property
    def private_mode_enabled(self) -> bool:
        """Возвращает флаг private mode."""
        return self.preferences.private_mode_enabled

    @private_mode_enabled.setter
    def private_mode_enabled(self, enabled: object) -> None:
        self.preferences = self.preferences.with_private_mode(enabled)

    @property
    def total_tokens(self) -> int:
        """Возвращает общий счётчик токенов."""
        return self.preferences.total_tokens

    @total_tokens.setter
    def total_tokens(self, token_count: object) -> None:
        self.preferences = self.preferences.with_total_tokens(token_count)

    def set_private_mode(self, enabled: object) -> None:
        """Переключает private mode для истории текста.

        В private mode история не загружается из persistence-адаптера и не
        сохраняется между перезапусками. Уже сохранённая история остаётся
        в defaults, но скрывается до выхода из private mode.

        Args:
            enabled: Нужно ли включить private mode.
        """
        self.private_mode_enabled = enabled
        self.settings_store.save_bool(Config.DEFAULTS_KEY_PRIVATE_MODE, self.private_mode_enabled)
        if self.private_mode_enabled:
            self._history_records = []
            self.history = []
        else:
            self._reload_persisted_history()
        if self.history_callback is not None:
            try:
                self.history_callback()
            except Exception:
                LOGGER.exception("⚠️ Ошибка в history_callback")

    def _current_time(self) -> float:
        """Возвращает текущее время в Unix timestamp."""
        return time.time()

    def _sync_history_state(self) -> None:
        """Синхронизирует публичный список истории с внутренними записями."""
        self.history = [record["text"] for record in self._history_records]

    def _sync_internal_history_from_public_list(self) -> None:
        """Подхватывает прямые изменения self.history, используемые в тестах."""
        if len(self._history_records) == len(self.history) and all(
            record["text"] == text for record, text in zip(self._history_records, self.history, strict=False)
        ):
            return

        current_time = self._current_time()
        self._history_records = [{"text": str(text), "created_at": current_time} for text in self.history]

    def _prune_expired_history(self) -> bool:
        """Удаляет записи истории старше 24 часов."""
        current_time = self._current_time()
        retained_records = []
        for record in self._history_records:
            normalized = normalize_history_record(record, current_time)
            if normalized is not None:
                retained_records.append(normalized)

        changed = retained_records != self._history_records
        self._history_records = retained_records
        self._sync_history_state()
        return changed

    def _reload_persisted_history(self) -> None:
        """Перечитывает историю из persistence-адаптера и сразу удаляет просроченные записи."""
        current_time = self._current_time()
        self._history_records = [
            normalized
            for item in self._load_history_items()
            if (normalized := normalize_history_record(item, current_time)) is not None
        ]
        self._sync_history_state()
        self._save_history_records(self._history_records)

    def prune_expired_history(self) -> bool:
        """Публично очищает историю старше 24 часов и сохраняет результат."""
        self._sync_internal_history_from_public_list()
        changed = self._prune_expired_history()
        if changed and not self.private_mode_enabled:
            self._save_history_records(self._history_records)
        return changed

    def _notify_token_usage_changed(self) -> None:
        """Вызывает callback обновления UI после изменения счётчика токенов."""
        if self.token_usage_callback is not None:
            try:
                self.token_usage_callback()
            except Exception:
                LOGGER.exception("⚠️ Ошибка в token_usage_callback")

    def add_token_usage(self, token_count: int) -> None:
        """Добавляет подтверждённое количество токенов к общему счётчику."""
        confirmed_tokens = max(int(token_count), 0)
        if confirmed_tokens == 0:
            return

        self.total_tokens = self.total_tokens + confirmed_tokens
        self.settings_store.save_int(Config.DEFAULTS_KEY_TOTAL_TOKENS, self.total_tokens)
        LOGGER.debug("🔢 Токены добавлены в счётчик: +%d, всего=%d", confirmed_tokens, self.total_tokens)
        self._notify_token_usage_changed()

    def _normalize_frontmost_application_signature(
        self,
        app_info: dict[str, str | int] | None,
    ) -> tuple[str, int, str] | None:
        """Нормализует краткую информацию об активном приложении для сравнения."""
        if app_info is None:
            return None

        bundle_id = str(app_info.get("bundle_id") or "").strip()
        name = str(app_info.get("name") or "").strip()
        try:
            pid = int(app_info.get("pid", -1))
        except (TypeError, ValueError):
            pid = -1

        if not bundle_id and not name and pid < 0:
            return None
        return (bundle_id, pid, name)

    def _frontmost_application_signature(self) -> tuple[str, int, str] | None:
        """Возвращает сигнатуру активного приложения через runtime-hook."""
        if self._frontmost_application_info_reader is None:
            return None

        try:
            return self._normalize_frontmost_application_signature(self._frontmost_application_info_reader())
        except Exception:
            LOGGER.exception("⚠️ Не удалось определить активное приложение для автоточки")
            return None

    def _reset_pending_period_prefix_for_next_dictation(self) -> None:
        """Сбрасывает состояние автоматической цепочки предложений."""
        self._pending_period_prefix_for_next_dictation = False
        self._sentence_chain_established = False
        self._pending_period_prefix_app_signature = None

    def _remember_period_prefix_for_next_dictation(self, *, established: bool) -> None:
        """Запоминает или продлевает цепочку автоматического связывания предложений."""
        self._pending_period_prefix_for_next_dictation = True
        self._sentence_chain_established = established
        if self._pending_period_prefix_app_signature is None:
            self._pending_period_prefix_app_signature = self._frontmost_application_signature()

    def _trailing_period_was_removed(self, text: str) -> bool:
        """Проверяет, сняла ли постобработка финальную точку у текущего текста."""
        if not text or not self.remove_trailing_period_for_single_sentence_enabled:
            return False
        return RemoveTrailingPeriodForSingleSentenceRule().apply(text) != text

    def _text_ends_with_terminal_punctuation(self, text: str) -> bool:
        """Проверяет, заканчивается ли текст завершающим знаком препинания."""
        stripped_text = text.rstrip()
        if not stripped_text:
            return False

        while stripped_text and stripped_text[-1] in ('"', "'", ")", "]", "}", "»"):
            stripped_text = stripped_text[:-1]
        if not stripped_text:
            return False
        return stripped_text.endswith((".", "!", "?", "…"))

    def _ensure_terminal_punctuation(self, text: str) -> str:
        """Добавляет завершающую точку, если фрагмент её не содержит."""
        if not text or self._text_ends_with_terminal_punctuation(text):
            return text
        return f"{text}."

    def _apply_pending_period_prefix(self, text: str) -> str:
        """Форматирует дополнение поля; старый runtime без AX-hook использует цепочку."""
        if not text:
            return text
        if not self.restore_trailing_period_on_next_dictation_enabled:
            return text
        if self._text_input_context_reader is not None:
            try:
                context = self._text_input_context_reader()
            except Exception:
                LOGGER.debug("Контекст поля ввода недоступен; используется обычная вставка")
                return text
            return format_dictation_for_context(text, context) if context is not None else text
        if not self._pending_period_prefix_for_next_dictation:
            return text
        prefix = " " if self._sentence_chain_established else ". "
        return self._ensure_terminal_punctuation(f"{prefix}{text}")

    def handle_keyboard_activity(self) -> None:
        """Сбрасывает продолжение фразы после любого ручного ввода с клавиатуры."""
        self._reset_pending_period_prefix_for_next_dictation()

    def handle_frontmost_application_change(self, app_info: dict[str, str | int] | None) -> None:
        """Сбрасывает продолжение фразы, если пользователь ушёл в другое приложение."""
        if not self._pending_period_prefix_for_next_dictation:
            return
        if self._pending_period_prefix_app_signature is None:
            return

        current_signature = self._normalize_frontmost_application_signature(app_info)
        if current_signature is None:
            return
        if current_signature != self._pending_period_prefix_app_signature:
            self._reset_pending_period_prefix_for_next_dictation()

    def _type_text_via_cgevent(self, text: str) -> None:
        """Вставляет текст через отправку Unicode-символов посредством CGEvent.

        Разбивает текст на пакеты и отправляет каждый пакет как пару
        keyDown/keyUp событий с прикреплённой Unicode-строкой.
        Не трогает буфер обмена.

        Args:
            text: Текст для ввода.

        Raises:
            RuntimeError: Если не удалось создать источник событий.
        """
        if self._type_text_via_cgevent_runtime is None:
            raise RuntimeError("CGEvent runtime не настроен")
        self._type_text_via_cgevent_runtime(text)

    def _insert_text_via_ax(self, text: str) -> None:
        """Вставляет текст через macOS Accessibility API.

        Находит сфокусированный элемент UI и записывает текст
        через атрибут kAXSelectedTextAttribute, что вставляет текст
        в позицию курсора или заменяет выделение.
        Не трогает буфер обмена.

        Args:
            text: Текст для вставки.

        Raises:
            RuntimeError: Если не удалось получить сфокусированный элемент
                или записать текст через Accessibility API.
        """
        if self._insert_text_via_ax_runtime is None:
            raise RuntimeError("AX runtime не настроен")
        self._insert_text_via_ax_runtime(text)

    def _read_clipboard(self) -> str | None:
        """Читает текст из системного буфера обмена через runtime-адаптер."""
        if self._clipboard_reader is None:
            raise RuntimeError("Clipboard read runtime не настроен")
        return self._clipboard_reader()

    def _copy_to_clipboard(self, text: str) -> None:
        """Копирует текст в системный буфер обмена через runtime-адаптер."""
        if self._clipboard_writer is None:
            raise RuntimeError("Clipboard write runtime не настроен")
        self._clipboard_writer(text)

    def _load_history_items(self) -> list[Any]:
        """Читает сырые записи истории через runtime-адаптер."""
        return self._history_item_loader()

    def _save_history_records(self, records: list[HistoryRecord]) -> None:
        """Сохраняет нормализованные записи истории через runtime-адаптер."""
        self._history_record_saver(records)

    def _notify_user(self, title: str, message: str) -> None:
        """Показывает системное уведомление через injected runtime-hook."""
        self._notify_user_runtime(title, message)

    def _is_accessibility_trusted(self) -> bool:
        """Проверяет право Accessibility через injected runtime-hook."""
        return self._accessibility_status_reader()

    def _get_input_monitoring_status(self) -> bool | None:
        """Проверяет право Input Monitoring через injected runtime-hook."""
        return self._input_monitoring_status_reader()

    def _request_accessibility_permission(self) -> bool:
        """Повторно запрашивает право Accessibility через runtime-hook."""
        return self._request_accessibility_permission_runtime()

    def _request_input_monitoring_permission(self) -> bool | None:
        """Повторно запрашивает право Input Monitoring через runtime-hook."""
        return self._request_input_monitoring_permission_runtime()

    def _warn_missing_accessibility_permission(self) -> None:
        """Вызывает предупреждение о недостающем Accessibility."""
        self._warn_missing_accessibility_permission_runtime()

    def _warn_missing_input_monitoring_permission(self) -> None:
        """Вызывает предупреждение о недостающем Input Monitoring."""
        self._warn_missing_input_monitoring_permission_runtime()

    def _copy_result_to_clipboard_fallback(self, text: str) -> bool:
        """Пытается сохранить результат в буфер обмена для ручной вставки."""
        try:
            self._copy_to_clipboard(text)
        except Exception:
            LOGGER.exception("⚠️ Не удалось сохранить распознанный текст в буфер обмена")
            return False
        return True

    def _fallback_storage_message(self, *, clipboard_saved: bool) -> str:
        """Формирует хвост пользовательского сообщения о сохранённом результате."""
        if clipboard_saved:
            return "сохранён в буфер обмена и историю"
        return "сохранён в историю"

    def _paste_via_clipboard(self, text: str) -> None:
        """Вставляет текст через буфер обмена с последующим восстановлением.

        Сохраняет текущее содержимое буфера обмена, записывает новый текст,
        отправляет Cmd+V, а затем восстанавливает предыдущее содержимое.

        Args:
            text: Текст для вставки.

        Raises:
            RuntimeError: Если не удалось создать keyboard events.
        """
        old_clipboard = self._read_clipboard()
        try:
            self._copy_to_clipboard(text)
            self._send_cmd_v()
            time.sleep(Config.CLIPBOARD_RESTORE_DELAY)
        finally:
            if old_clipboard is not None:
                try:
                    self._copy_to_clipboard(old_clipboard)
                    LOGGER.debug("📋 Буфер обмена восстановлен")
                except Exception:
                    LOGGER.exception("⚠️ Не удалось восстановить буфер обмена")
            else:
                LOGGER.debug("📋 Предыдущее содержимое буфера было пустым, восстановление не требуется")

    def _send_cmd_v(self) -> None:
        """Отправляет системные keyboard events для Cmd+V."""
        if self._send_cmd_v_runtime is None:
            raise RuntimeError("Cmd+V runtime не настроен")
        self._send_cmd_v_runtime()

    @property
    def history_records(self) -> list[HistoryRecord]:
        """Возвращает записи истории вместе с исходным ASR-текстом, если он сохранён."""
        self._sync_internal_history_from_public_list()
        return [record.copy() for record in self._history_records]

    def add_to_history(self, text: str, original_text: str | None = None) -> None:
        """Добавляет распознанный текст в историю.

        Вставляет текст в начало списка, удаляет записи старше 24 часов,
        сохраняет через persistence-адаптер и вызывает callback для обновления UI.

        Args:
            text: Исправленный распознанный текст.
            original_text: Исходная расшифровка до исправления повтора.
        """
        self._sync_internal_history_from_public_list()
        self._prune_expired_history()
        record: HistoryRecord = {"text": text, "created_at": self._current_time()}
        if original_text and original_text != text:
            record["original_text"] = original_text
        self._history_records.insert(0, record)
        self._sync_history_state()
        if not self.private_mode_enabled:
            self._save_history_records(self._history_records)
        LOGGER.debug("📜 Текст добавлен в историю (%d записей)", len(self.history))
        if self.history_callback is not None:
            try:
                self.history_callback()
            except Exception:
                LOGGER.exception("⚠️ Ошибка в history_callback")

    def _run_transcription(self, audio_data: npt.NDArray[np.float32], language: str | None) -> dict[str, Any]:
        """Запускает один проход распознавания с заданными параметрами языка."""
        if self._transcription_runner is None:
            raise RuntimeError("Whisper runtime не настроен")
        kwargs = {"dictionary": self.asr_dictionary} if self.asr_dictionary.strip() else {}
        result = self._transcription_runner(audio_data, self.model_name, language, **kwargs)
        if warning := result.get("dictionary_warning"):
            self._notify_user_runtime("Словарь распознавания", str(warning))
        return result

    @property
    def asr_dictionary(self) -> str:
        """Возвращает общий словарь для поддерживающих подсказку моделей."""
        return self.preferences.asr_dictionary

    @asr_dictionary.setter
    def asr_dictionary(self, text: str) -> None:
        self.preferences = replace(self.preferences, asr_dictionary=text.strip())

    def _asr_backend_name(self) -> str:
        """Возвращает короткое имя ASR backend-а по текущей модели."""
        if self.model_name.strip().lower() == Config.OPENAI_WHISPER_MODEL_REPO.lower():
            return "openai-whisper-transformers"
        if self.model_name.strip().lower() == Config.WHISPER_RUSSIAN_MODEL_REPO.lower():
            return "whisper-russian-transformers"
        if self.model_name.strip().lower() == Config.NOESIS_WHISPER_MODEL_REPO.lower():
            return "noesis-whisper-transformers"
        normalized_model = self.model_name.rsplit("/", maxsplit=1)[-1].lower()
        if "gigaam-multilingual@large_ctc" in normalized_model:
            return "gigaam-multilingual-large-ctc"
        if normalized_model.startswith("gigaam-v3-e2e-rnnt"):
            return "gigaam-v3-e2e-rnnt"
        if normalized_model.startswith("qwen3-asr"):
            return "qwen3-asr"
        return "mlx_whisper"

    def _preprocess_audio(self, audio_data: Any, language: str | None) -> PreprocessedAudio:
        """Приводит записанное аудио к контракту ASR-модели."""
        preprocessed = self._audio_preprocessor(
            audio_data,
            language,
            enable_gain_normalization=self.gain_normalization_enabled,
        )
        preprocessed.diagnostics.setdefault("asr_backend", self._asr_backend_name())
        preprocessed.diagnostics.setdefault("model_name", self.model_name)
        return preprocessed

    def _save_recording_artifacts(
        self,
        stem: str,
        raw_audio: Any,
        preprocessed_audio: PreprocessedAudio,
        diagnostics: dict[str, Any],
    ) -> Any:
        """Сохраняет raw/final WAV-артефакты, если store это поддерживает."""
        save_recording_artifacts = getattr(self.diagnostics_store, "save_recording_artifacts", None)
        if save_recording_artifacts is not None:
            return save_recording_artifacts(stem, raw_audio, preprocessed_audio, diagnostics)
        return self.diagnostics_store.save_audio_recording(stem, preprocessed_audio.audio, diagnostics)

    def _remove_transcript_repetition(self, text: str) -> str:
        """Сокращает полный повтор до форматирования и вычисления автоточки."""
        if not self.remove_repeated_transcript_enabled:
            return text
        reduced = RemoveRepeatedTranscriptRule().apply(text)
        if reduced != text:
            LOGGER.info("✨ Сокращён полный повтор ASR: длина=%s → %s", len(text), len(reduced))
        return reduced

    def _build_text_postprocessor(self) -> TranscriptionPostprocessor:
        """Собирает цепочку включённых правил постобработки распознанного текста."""
        rules: list[TranscriptionPostprocessingRule] = []
        if self.capitalize_first_letter_enabled:
            rules.append(CapitalizeFirstLetterRule())
        if self.remove_trailing_period_for_single_sentence_enabled:
            rules.append(RemoveTrailingPeriodForSingleSentenceRule())
        return TranscriptionPostprocessor(rules=tuple(rules))

    def _postprocess_transcribed_text(self, text: str) -> str:
        """Применяет постобработку к непустому результату распознавания."""
        if not text:
            return text
        return self._build_text_postprocessor().apply(text)

    def transcribe(self, audio_data: Any, language: str | None = None) -> None:
        """Распознает аудио и вставляет результат в активное приложение.

        Args:
            audio_data: Записанное аудио или legacy-массив float32.
            language: Необязательный код языка для улучшения распознавания.
        """
        stem = self.diagnostics_store.artifact_stem()
        preprocessed_audio = self._preprocess_audio(audio_data, language)
        final_audio = preprocessed_audio.audio
        diagnostics = dict(preprocessed_audio.diagnostics)
        diagnostics.update(build_audio_diagnostics(final_audio, language))
        diagnostics["asr_backend"] = self._asr_backend_name()
        diagnostics["model_name"] = self.model_name
        audio_duration_seconds = diagnostics["duration_seconds"]
        rms_energy = diagnostics["rms_energy"]
        peak_amplitude = diagnostics["peak_amplitude"]
        artifact_paths = self._save_recording_artifacts(stem, audio_data, preprocessed_audio, diagnostics)
        if artifact_paths is None:
            LOGGER.info(
                "🔍 Диагностика аудио: profile=%s, capture=%s/%s, final=%s, длительность=%.2f с, RMS=%.6f, peak=%.6f, "
                "VAD=%s, gain=%.2f dB, language=%s",
                diagnostics.get("profile_name"),
                diagnostics.get("capture_sample_rate"),
                diagnostics.get("capture_format"),
                diagnostics.get("final_sample_rate"),
                audio_duration_seconds,
                rms_energy,
                peak_amplitude,
                diagnostics.get("vad_speech_duration_s"),
                diagnostics.get("gain_applied_db", 0.0),
                language,
            )
        else:
            LOGGER.info(
                "🔍 Диагностика аудио: profile=%s, capture=%s/%s, final=%s, длительность=%.2f с, RMS=%.6f, peak=%.6f, "
                "VAD=%s, gain=%.2f dB, language=%s, artifacts=%s",
                diagnostics.get("profile_name"),
                diagnostics.get("capture_sample_rate"),
                diagnostics.get("capture_format"),
                diagnostics.get("final_sample_rate"),
                audio_duration_seconds,
                rms_energy,
                peak_amplitude,
                diagnostics.get("vad_speech_duration_s"),
                diagnostics.get("gain_applied_db", 0.0),
                language,
                artifact_paths,
            )
        if audio_duration_seconds < Config.SHORT_AUDIO_WARNING_SECONDS:
            LOGGER.warning("⚠️ Аудио короткое (%.2f с), но распознавание всё равно будет запущено", audio_duration_seconds)
        if rms_energy < Config.SILENCE_RMS_THRESHOLD:
            LOGGER.warning(
                "🔇 Аудио очень тихое (RMS=%.6f < %.4f), но распознавание всё равно будет запущено",
                rms_energy,
                Config.SILENCE_RMS_THRESHOLD,
            )
        if diagnostics.get("skip_asr"):
            LOGGER.warning("🔇 ASR пропущен: запись похожа на тишину/no-speech")
            self.diagnostics_store.save_transcription_artifacts(stem, diagnostics, text="", error_message="No speech")
            self._notify_user(
                "MLX Whisper Dictation",
                "Речь не обнаружена. Проверьте микрофон, уровень сигнала и попробуйте ещё раз.",
            )
            return

        try:
            result = self._run_transcription(final_audio, language)
        except Exception:
            LOGGER.exception("❌ Ошибка распознавания")
            self.diagnostics_store.save_transcription_artifacts(stem, diagnostics, error_message="Ошибка распознавания")
            self._notify_user(
                "MLX Whisper Dictation",
                "Ошибка распознавания. Смотрите stderr.log.",
            )
            return

        text = str(result.get("text", "")).strip()
        LOGGER.info("🧠 Первый проход распознавания завершен, длина текста=%s, текст=%r", len(text), text[:120])

        if not text and language is not None:
            LOGGER.info("🔄 Первый проход вернул пустой результат, повторяю распознавание без фиксированного языка")
            try:
                result = self._run_transcription(final_audio, None)
            except Exception:
                LOGGER.exception("❌ Ошибка повторного распознавания без языка")
            else:
                text = str(result.get("text", "")).strip()
                LOGGER.info("🧠 Повторный проход завершен, длина текста=%s, текст=%r", len(text), text[:120])

        original_text = text
        text = self._remove_transcript_repetition(text)
        repetition_was_removed = text != original_text
        raw_text = str(result.get("dictionary_original_text") or original_text) if (
            repetition_was_removed or result.get("dictionary_original_text")
        ) else None
        trailing_period_was_removed = self._trailing_period_was_removed(text)
        text = self._postprocess_transcribed_text(text)
        self.diagnostics_store.save_transcription_artifacts(stem, diagnostics, result=result, text=text)
        self.add_token_usage(extract_transcription_token_count(result))

        if not text:
            LOGGER.warning("⚠️ Результат распознавания пустой")
            self._notify_user(
                "MLX Whisper Dictation",
                "Речь не распознана. Проверьте микрофон, уровень сигнала и попробуйте еще раз.",
            )
            return

        if should_reject_hallucination(text, rms_energy):
            LOGGER.warning("👻 Отброшен вероятный галлюцинаторный результат: %r", text)
            return

        # Проверяем разрешения macOS, необходимые для всех методов автовставки
        if not self._is_accessibility_trusted():
            LOGGER.warning("🔐 Перед вставкой нет доступа к Accessibility, повторно запрашиваю разрешение")
            self._request_accessibility_permission()
            time.sleep(0.2)

        if self._get_input_monitoring_status() is not True:
            LOGGER.warning("🔐 Перед вставкой нет доступа к Input Monitoring, повторно запрашиваю разрешение")
            self._request_input_monitoring_permission()
            time.sleep(0.2)

        pending_period_prefix_was_active = self._pending_period_prefix_for_next_dictation
        output_text = self._apply_pending_period_prefix(text)

        # Сохраняем только диктовку; прочитанный текст поля в историю не попадает.
        if raw_text:
            self.add_to_history(output_text, raw_text)
        else:
            self.add_to_history(output_text)

        if not self._is_accessibility_trusted():
            self._reset_pending_period_prefix_for_next_dictation()
            self._warn_missing_accessibility_permission()
            clipboard_saved = self._copy_result_to_clipboard_fallback(output_text)
            self._notify_user(
                "MLX Whisper Dictation",
                "Текст распознан и "
                f"{self._fallback_storage_message(clipboard_saved=clipboard_saved)}. "
                "Вставьте его вручную, потому что у приложения нет доступа к Accessibility.",
            )
            return

        if self._get_input_monitoring_status() is False:
            self._reset_pending_period_prefix_for_next_dictation()
            self._warn_missing_input_monitoring_permission()
            clipboard_saved = self._copy_result_to_clipboard_fallback(output_text)
            self._notify_user(
                "MLX Whisper Dictation",
                "Текст распознан и "
                f"{self._fallback_storage_message(clipboard_saved=clipboard_saved)}. "
                "Вставьте его вручную, потому что macOS не дала доступ к Input Monitoring.",
            )
            return

        # Собираем цепочку включённых методов вставки
        methods = []
        if self.paste_cgevent_enabled:
            methods.append(("Прямой ввод (CGEvent)", self._type_text_via_cgevent))
        if self.paste_ax_enabled:
            methods.append(("Accessibility API", self._insert_text_via_ax))
        if self.paste_clipboard_enabled:
            methods.append(("Буфер обмена (Cmd+V)", self._paste_via_clipboard))

        if not methods:
            LOGGER.warning("⚠️ Ни один метод вставки не включён")
            self._reset_pending_period_prefix_for_next_dictation()
            clipboard_saved = self._copy_result_to_clipboard_fallback(output_text)
            self._notify_user(
                "MLX Whisper Dictation",
                "Текст распознан и "
                f"{self._fallback_storage_message(clipboard_saved=clipboard_saved)}. "
                "Включите хотя бы один метод вставки в меню приложения.",
            )
            return

        inserted = False
        for method_name, method_fn in methods:
            try:
                method_fn(output_text)
                LOGGER.info("✅ Текст вставлен через: %s", method_name)
                inserted = True
                break
            except Exception:
                LOGGER.exception("⚠️ Метод «%s» не сработал", method_name)

        if inserted:
            if not self.restore_trailing_period_on_next_dictation_enabled:
                self._reset_pending_period_prefix_for_next_dictation()
            elif pending_period_prefix_was_active:
                self._remember_period_prefix_for_next_dictation(established=True)
            elif trailing_period_was_removed:
                self._remember_period_prefix_for_next_dictation(established=False)
            else:
                self._reset_pending_period_prefix_for_next_dictation()
            return

        if not inserted:
            self._reset_pending_period_prefix_for_next_dictation()
            clipboard_saved = self._copy_result_to_clipboard_fallback(output_text)
            self._notify_user(
                "MLX Whisper Dictation",
                "Не удалось вставить текст автоматически. "
                f"Результат {self._fallback_storage_message(clipboard_saved=clipboard_saved)}.",
            )

    def transcribe_to_text(self, audio_data: Any, language: str | None = None) -> str | None:
        """Распознаёт аудио через Whisper и возвращает текст без вставки.

        Выполняет диагностику аудио, один проход Whisper, учёт токенов
        и проверку на галлюцинации. Не вставляет текст и не работает с LLM.

        Args:
            audio_data: Записанное аудио или legacy-массив float32.
            language: Необязательный код языка для улучшения распознавания.

        Returns:
            Распознанный текст или None, если речь не обнаружена
            или результат отброшен как галлюцинация.
        """
        stem = self.diagnostics_store.artifact_stem()
        preprocessed_audio = self._preprocess_audio(audio_data, language)
        final_audio = preprocessed_audio.audio
        diagnostics = dict(preprocessed_audio.diagnostics)
        diagnostics.update(build_audio_diagnostics(final_audio, language))
        diagnostics["asr_backend"] = self._asr_backend_name()
        diagnostics["model_name"] = self.model_name
        audio_duration_seconds = diagnostics["duration_seconds"]
        rms_energy = diagnostics["rms_energy"]
        self._save_recording_artifacts(stem, audio_data, preprocessed_audio, diagnostics)

        if audio_duration_seconds < Config.SHORT_AUDIO_WARNING_SECONDS:
            LOGGER.warning("⚠️ Аудио короткое (%.2f с)", audio_duration_seconds)
        if rms_energy < Config.SILENCE_RMS_THRESHOLD:
            LOGGER.warning("🔇 Аудио тихое (RMS=%.6f)", rms_energy)
        if diagnostics.get("skip_asr"):
            LOGGER.warning("🔇 ASR пропущен: запись похожа на тишину/no-speech")
            self._notify_user("MLX Whisper Dictation", "Речь не обнаружена. Попробуйте ещё раз.")
            return None

        try:
            result = self._run_transcription(final_audio, language)
        except Exception:
            LOGGER.exception("❌ Ошибка распознавания")
            self._notify_user("MLX Whisper Dictation", "Ошибка распознавания. Смотрите stderr.log.")
            return None

        original_text = str(result.get("text", "")).strip()
        text = self._remove_transcript_repetition(original_text)
        repetition_was_removed = text != original_text
        raw_text = str(result.get("dictionary_original_text") or original_text) if (
            repetition_was_removed or result.get("dictionary_original_text")
        ) else None
        text = self._postprocess_transcribed_text(text)
        LOGGER.info("🧠 Транскрипция завершена: длина=%d, текст=%r", len(text), text[:120])
        self.add_token_usage(extract_transcription_token_count(result))

        if not text:
            LOGGER.warning("⚠️ Пустая транскрипция")
            self._notify_user("MLX Whisper Dictation", "Речь не распознана. Попробуйте ещё раз.")
            return None

        if should_reject_hallucination(text, rms_energy):
            LOGGER.warning("👻 Отброшен галлюцинаторный результат: %r", text)
            return None

        if raw_text:
            self.add_to_history(text, raw_text)
        return text
