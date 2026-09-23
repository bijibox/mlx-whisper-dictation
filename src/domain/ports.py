"""Протоколы внешних зависимостей доменного и прикладного слоя."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    from .asr_dictionary import DictionaryBudget
    from .reader_types import TTSVoice
    from .types import (
        AppSnapshot,
        AudioDeviceInfo,
        AudioDiagnostics,
        HistoryRecord,
        MicrophoneProfile,
    )


class ToggleableApp(Protocol):
    """Протокол приложения, управляемого через горячие клавиши."""

    started: bool

    def toggle(self) -> None:
        """Переключает приложение между состояниями записи и ожидания."""
        ...


class StatusBarControllerProtocol(Protocol):
    """Протокол контроллера, которым управляет menu bar UI-адаптер."""

    state: str
    started: bool
    elapsed_time: int
    model_name: str
    model_repo: str
    asr_dictionary: str
    hotkey_status: str
    secondary_hotkey_status: str
    llm_hotkey_status: str
    rsvp_hotkey_status: str
    tts_hotkey_status: str
    llm_prompt_name: str
    performance_mode: str
    max_time: float | None
    max_time_options: list[float | None]
    model_options: list[str]
    languages: list[str] | None
    current_language: str | None
    input_devices: list[AudioDeviceInfo]
    current_input_device: AudioDeviceInfo | None
    audio_profile_name: str
    high_quality_mac_builtin_enabled: bool
    permission_status: dict[str, bool | None]
    microphone_profiles: list[MicrophoneProfile]
    show_recording_notification: bool
    show_recording_overlay: bool
    show_recording_time_in_menu_bar: bool
    private_mode_enabled: bool
    paste_cgevent_enabled: bool
    paste_ax_enabled: bool
    paste_clipboard_enabled: bool
    capitalize_first_letter_enabled: bool
    remove_trailing_period_for_single_sentence_enabled: bool
    restore_trailing_period_on_next_dictation_enabled: bool
    gain_normalization_enabled: bool
    audio_artifact_cleanup_enabled: bool
    llm_clipboard_enabled: bool
    history: list[str]
    history_records: list[HistoryRecord]
    total_tokens: int
    recording_overlay: RecordingOverlayProtocol
    key_listener: Any
    start_time: float | None
    primary_key_combination: str
    secondary_key_combination: str
    llm_key_combination: str
    rsvp_key_combination: str
    tts_key_combination: str
    llm_model_name: str
    llm_model_options: list[str]
    reader_rsvp_wpm: int
    reader_rsvp_chunk_size: int
    reader_rsvp_font_size: int
    reader_tts_rate_multiplier: float
    reader_tts_voice_id: str | None
    reader_tts_max_minutes: int
    reader_tts_engine: str
    reader_tts_mlx_model: str
    reader_tts_mlx_voice_description: str
    reader_preprocess_enabled: bool

    def subscribe(self, callback: Callable[[AppSnapshot], None]) -> None:
        """Подписывает UI на обновления snapshot."""
        ...

    def snapshot(self) -> AppSnapshot:
        """Возвращает текущий snapshot состояния."""
        ...

    def microphone_menu_title(self, device_info: AudioDeviceInfo | None) -> str:
        """Формирует подпись устройства ввода для UI."""
        ...

    def is_microphone_profile_active(self, profile: MicrophoneProfile) -> bool:
        """Сообщает, активен ли быстрый профиль."""
        ...

    def prune_expired_history(self) -> None:
        """Удаляет устаревшие записи истории, если это поддерживается."""
        ...

    def set_state(self, state: str) -> None:
        """Обновляет runtime-состояние контроллера."""
        ...

    def set_permission_status(self, permission_name: str, status: bool | None) -> None:
        """Обновляет статус системного разрешения."""
        ...

    def change_input_device(self, index: int) -> None:
        """Меняет активное устройство ввода."""
        ...

    def change_language(self, language: str) -> None:
        """Меняет активный язык распознавания."""
        ...

    def change_model(self, model: str) -> None:
        """Меняет модель распознавания."""
        ...

    def change_max_time(self, max_time: float | None) -> None:
        """Меняет лимит записи."""
        ...

    def measure_asr_dictionary(self, text: str) -> DictionaryBudget:
        """Возвращает текущий расход токенов словаря."""
        ...

    def change_asr_dictionary(self, text: str) -> None:
        """Проверяет и сохраняет словарь распознавания."""
        ...

    def suggest_microphone_profile_name(self) -> str:
        """Предлагает имя нового профиля микрофона."""
        ...

    def add_current_microphone_profile(self, profile_name: str) -> None:
        """Сохраняет текущий профиль микрофона."""
        ...

    def apply_microphone_profile(self, profile_name: str) -> None:
        """Применяет профиль микрофона."""
        ...

    def delete_microphone_profile(self, profile_name: str) -> None:
        """Удаляет профиль микрофона."""
        ...

    def change_hotkey(self) -> None:
        """Меняет основной хоткей."""
        ...

    def change_secondary_hotkey(self) -> None:
        """Меняет дополнительный хоткей."""
        ...

    def change_llm_hotkey(self) -> None:
        """Меняет LLM-хоткей."""
        ...

    def change_rsvp_hotkey(self) -> None:
        """Меняет RSVP-хоткей."""
        ...

    def change_tts_hotkey(self) -> None:
        """Меняет TTS-хоткей."""
        ...

    def request_accessibility_access(self) -> None:
        """Повторно запрашивает Accessibility."""
        ...

    def request_input_monitoring_access(self) -> None:
        """Повторно запрашивает Input Monitoring."""
        ...

    def toggle_recording_notification(self) -> None:
        """Переключает уведомление о старте записи."""
        ...

    def toggle_recording_overlay(self) -> None:
        """Переключает overlay записи."""
        ...

    def toggle_recording_time_in_menu_bar(self) -> None:
        """Переключает таймер записи в menu bar."""
        ...

    def toggle_high_quality_mac_builtin(self) -> None:
        """Переключает автоматический MacBook HQ-профиль."""
        ...

    def toggle_gain_normalization(self) -> None:
        """Переключает бережную нормализацию аудио."""
        ...

    def toggle_audio_artifact_cleanup(self) -> None:
        """Переключает автоочистку диагностических WAV-записей."""
        ...

    def open_recordings_directory(self) -> None:
        """Открывает папку диагностических WAV-записей."""
        ...

    def change_performance_mode(self, performance_mode: object) -> None:
        """Меняет режим производительности."""
        ...

    def toggle_private_mode(self) -> None:
        """Переключает приватный режим."""
        ...

    def toggle_paste_cgevent(self) -> None:
        """Переключает ввод через CGEvent."""
        ...

    def toggle_paste_ax(self) -> None:
        """Переключает ввод через Accessibility API."""
        ...

    def toggle_paste_clipboard(self) -> None:
        """Переключает ввод через буфер обмена."""
        ...

    def toggle_llm_clipboard(self) -> None:
        """Переключает использование буфера обмена для LLM."""
        ...

    def toggle_rsvp(self) -> None:
        """Запускает или закрывает RSVP reader."""
        ...

    def toggle_tts(self) -> None:
        """Запускает или останавливает TTS reader."""
        ...

    def change_reader_rsvp_wpm(self, wpm: int) -> None:
        """Меняет скорость RSVP."""
        ...

    def change_reader_rsvp_chunk_size(self, chunk_size: int) -> None:
        """Меняет размер RSVP chunk-а."""
        ...

    def change_reader_rsvp_font_size(self, font_size: int) -> None:
        """Меняет размер шрифта RSVP."""
        ...

    def change_reader_tts_rate_multiplier(self, rate_multiplier: float) -> None:
        """Меняет множитель скорости TTS."""
        ...

    def change_reader_tts_voice(self, voice_id: str | None) -> None:
        """Меняет системный голос TTS."""
        ...

    def change_reader_tts_max_minutes(self, max_minutes: int) -> None:
        """Меняет лимит длительности TTS."""
        ...

    def change_reader_tts_engine(self, engine: str) -> None:
        """Меняет backend TTS."""
        ...

    def change_reader_tts_mlx_model(self, model_name: str) -> None:
        """Меняет MLX TTS-модель."""
        ...

    def change_reader_tts_mlx_voice_description(self, description: str) -> None:
        """Меняет описание голоса MLX TTS."""
        ...

    def toggle_reader_preprocess(self) -> None:
        """Переключает LLM-предобработку reader."""
        ...

    def reader_available_tts_voices(self) -> list[TTSVoice]:
        """Возвращает доступные системные голоса."""
        ...

    def toggle_remove_repeated_transcript(self) -> None:
        """Переключает удаление полных повторов ASR."""
        ...

    def toggle_capitalize_first_letter(self) -> None:
        """Переключает правило заглавной буквы после распознавания."""
        ...

    def toggle_remove_trailing_period_for_single_sentence(self) -> None:
        """Переключает удаление точки в конце одного предложения."""
        ...

    def toggle_restore_trailing_period_on_next_dictation(self) -> None:
        """Переключает автоточку перед следующей диктовкой."""
        ...

    def copy_history_text(self, text: str) -> None:
        """Копирует текст истории в системный буфер обмена."""
        ...

    def start_recording(self) -> None:
        """Запускает запись."""
        ...

    def stop_recording(self) -> None:
        """Останавливает запись."""
        ...

    def on_status_tick(self) -> None:
        """Обрабатывает очередной тик UI-таймера."""
        ...

    def toggle(self) -> None:
        """Переключает обычный сценарий записи."""
        ...

    def toggle_llm(self) -> None:
        """Переключает LLM-сценарий."""
        ...

    def handle_escape_keycode(self, keycode: int) -> None:
        """Обрабатывает нажатие Escape."""
        ...

    def cancel_recording(self) -> None:
        """Отменяет активную запись."""
        ...

    def download_llm_model(self) -> None:
        """Запускает загрузку LLM-модели."""
        ...

    def change_llm_prompt(self, prompt_name: str) -> None:
        """Меняет активный LLM-промпт."""
        ...

    def change_llm_model(self, model_name: str) -> None:
        """Меняет LLM-модель."""
        ...


class RecorderProtocol(Protocol):
    """Протокол runtime-записи звука."""

    def start(self, language: str | None = None, on_audio_ready: Any | None = None) -> None:
        """Запускает запись."""
        ...

    def stop(self) -> None:
        """Останавливает запись."""
        ...

    def cancel(self) -> None:
        """Отменяет запись."""
        ...

    def set_input_device(self, device_info: AudioDeviceInfo | None = None) -> None:
        """Меняет активное устройство ввода."""
        ...

    def set_performance_mode(self, performance_mode: str) -> None:
        """Переключает режим производительности."""
        ...

    def set_high_quality_mac_builtin(self, enabled: object) -> None:
        """Переключает MacBook HQ-профиль."""
        ...

    def set_status_callback(self, status_callback: Any) -> None:
        """Регистрирует callback статуса."""
        ...

    def set_permission_callback(self, permission_callback: Any) -> None:
        """Регистрирует callback разрешений."""
        ...

    def set_error_callback(self, error_callback: Any) -> None:
        """Регистрирует callback ошибок."""
        ...


class RecordingOverlayProtocol(Protocol):
    """Протокол overlay-индикатора записи."""

    def show(self) -> None:
        """Показывает overlay."""
        ...

    def hide(self) -> None:
        """Скрывает overlay."""
        ...

    def update_time(self, elapsed_seconds: int) -> None:
        """Обновляет таймер overlay."""
        ...


class DiagnosticsStoreProtocol(Protocol):
    """Протокол persistence диагностических артефактов."""

    def artifact_stem(self) -> str:
        """Возвращает stem для новой группы артефактов."""
        ...

    def save_audio_recording(
        self,
        stem: str,
        audio_data: Any,
        diagnostics: AudioDiagnostics,
    ) -> Any:
        """Сохраняет WAV-артефакт записи."""
        ...

    def save_recording_artifacts(
        self,
        stem: str,
        raw_audio: Any,
        preprocessed_audio: Any,
        diagnostics: dict[str, Any],
    ) -> Any:
        """Сохраняет raw/final WAV-артефакты записи."""
        ...

    def save_transcription_artifacts(
        self,
        stem: str,
        diagnostics: AudioDiagnostics,
        result: Any = None,
        text: str = "",
        error_message: str | None = None,
    ) -> None:
        """Сохраняет артефакты распознавания."""
        ...


class SettingsStoreProtocol(Protocol):
    """Протокол чтения и записи runtime-настроек."""

    def contains_key(self, key: str) -> bool:
        """Сообщает, существует ли ключ в хранилище."""
        ...

    def load_bool(self, key: str, fallback: bool) -> bool:
        """Читает bool."""
        ...

    def save_bool(self, key: str, value: bool) -> None:
        """Сохраняет bool."""
        ...

    def load_list(self, key: str) -> list[str]:
        """Читает список строк."""
        ...

    def save_list(self, key: str, value: list[str]) -> None:
        """Сохраняет список строк."""
        ...

    def load_int(self, key: str, fallback: int) -> int:
        """Читает int."""
        ...

    def save_int(self, key: str, value: int) -> None:
        """Сохраняет int."""
        ...

    def load_str(self, key: str, fallback: str | None = None) -> str | None:
        """Читает строку."""
        ...

    def save_str(self, key: str, value: object) -> None:
        """Сохраняет строку."""
        ...

    def load_max_time(self, fallback: int | float | None) -> int | float | None:
        """Читает лимит записи."""
        ...

    def save_max_time(self, value: int | float | None) -> None:
        """Сохраняет лимит записи."""
        ...

    def load_input_device_index(self) -> int | None:
        """Читает индекс микрофона."""
        ...

    def load_input_device_name(self) -> str | None:
        """Читает имя микрофона."""
        ...

    def save_input_device_index(self, value: int | None) -> None:
        """Сохраняет индекс микрофона."""
        ...

    def save_input_device_name(self, value: str | None) -> None:
        """Сохраняет имя микрофона."""
        ...

    def remove_key(self, key: str) -> None:
        """Удаляет ключ."""
        ...


class ClipboardPort(Protocol):
    """Протокол доступа к системному буферу обмена."""

    def read_text(self) -> str | None:
        """Читает текст из буфера."""
        ...

    def write_text(self, text: str) -> None:
        """Пишет текст в буфер."""
        ...


class HistoryStoreProtocol(Protocol):
    """Протокол persistence истории распознанного текста."""

    def load_items(self) -> list[Any]:
        """Читает сырые записи истории."""
        ...

    def save_records(self, records: list[HistoryRecord]) -> None:
        """Сохраняет нормализованные записи истории."""
        ...


class MicrophoneProfilesStoreProtocol(Protocol):
    """Протокол persistence быстрых профилей микрофона."""

    def load_profiles(self) -> list[MicrophoneProfile]:
        """Читает профили."""
        ...

    def save_profiles(self, profiles: list[MicrophoneProfile]) -> None:
        """Сохраняет профили."""
        ...


class SystemIntegrationPort(Protocol):
    """Протокол системных уведомлений и статусов разрешений."""

    def notify(self, title: str, message: str) -> None:
        """Показывает уведомление."""
        ...

    def get_accessibility_status(self) -> bool | None:
        """Возвращает статус Accessibility."""
        ...

    def get_input_monitoring_status(self) -> bool | None:
        """Возвращает статус Input Monitoring."""
        ...

    def request_accessibility_permission(self) -> bool:
        """Повторно запрашивает Accessibility."""
        ...

    def request_input_monitoring_permission(self) -> bool | None:
        """Повторно запрашивает Input Monitoring."""
        ...

    def warn_missing_accessibility_permission(self) -> None:
        """Показывает предупреждение об Accessibility."""
        ...

    def warn_missing_input_monitoring_permission(self) -> None:
        """Показывает предупреждение об Input Monitoring."""
        ...


class InputDeviceCatalogPort(Protocol):
    """Протокол перечисления устройств ввода."""

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        """Возвращает список доступных устройств."""
        ...


class HotkeyRuntimePort(Protocol):
    """Протокол runtime-диспетчера горячих клавиш."""

    def start(self) -> None:
        """Запускает listener."""
        ...

    def stop(self) -> None:
        """Останавливает listener."""
        ...

    def update_hotkeys(self, primary: str, secondary: str, llm: str, rsvp: str = "", tts: str = "") -> None:
        """Обновляет активные хоткеи без пересоздания runtime-объекта."""
        ...


class HotkeyCapturePort(Protocol):
    """Протокол UI-захвата новой комбинации клавиш."""

    def capture_combination(
        self,
        title: str,
        message: str,
        current_combination: str = "",
    ) -> str | None:
        """Открывает UI захвата хоткея."""
        ...


class LlmGatewayProtocol(Protocol):
    """Протокол доступа к LLM runtime."""

    last_token_usage: int
    download_progress_callback: Any | None

    def is_model_cached(self) -> bool:
        """Проверяет наличие модели в локальном кэше."""
        ...

    def set_performance_mode(self, performance_mode: str) -> None:
        """Меняет стратегию управления памятью."""
        ...

    def process_text(
        self,
        text: str,
        system_prompt: str,
        *,
        context: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Обрабатывает текст через LLM."""
        ...

    def ensure_model_downloaded(self) -> None:
        """Скачивает модель при необходимости."""
        ...

    def change_model(self, model_name: str) -> None:
        """Переключает LLM-модель."""
        ...
