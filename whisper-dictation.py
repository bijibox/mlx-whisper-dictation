"""Приложение офлайн-диктовки для macOS на базе MLX Whisper.

Модуль содержит menu bar приложение, которое записывает звук с микрофона,
распознает речь локально через MLX Whisper и вставляет результат в активное
поле ввода.
"""

import argparse
import ctypes
import json
import logging
import logging.handlers
import platform
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, cast

import AppKit
import mlx_whisper
import numpy as np
import objc
import pyaudio
import Quartz
import rumps
from Foundation import NSURL, NSDictionary, NSUserDefaults
from pynput import keyboard

DEFAULT_MODEL_NAME = "mlx-community/whisper-large-v3-turbo"
MODEL_PRESETS = [
    "mlx-community/whisper-large-v3-turbo",
    "mlx-community/whisper-large-v3-mlx",
    "mlx-community/whisper-turbo",
]
MAX_TIME_PRESETS = [15, 30, 45, 60, 90, None]
MIN_HOTKEY_PARTS = 2
DOUBLE_COMMAND_PRESS_INTERVAL = 0.5
STATUS_IDLE = "idle"
STATUS_RECORDING = "recording"
STATUS_TRANSCRIBING = "transcribing"
PERMISSION_GRANTED = "есть"
PERMISSION_DENIED = "нет"
PERMISSION_UNKNOWN = "неизвестно"
SILENCE_RMS_THRESHOLD = 0.0005
HALLUCINATION_RMS_THRESHOLD = 0.002
SHORT_AUDIO_WARNING_SECONDS = 0.3
MAX_DEBUG_ARTIFACTS = 10
LOG_DIR = Path.home() / "Library/Logs/whisper-dictation"
ACCESSIBILITY_SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
INPUT_MONITORING_SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
KEYCODE_COMMAND = 0x37
KEYCODE_V = 0x09
DEFAULTS_KEY_PASTE_CGEVENT = "paste_method_cgevent"
DEFAULTS_KEY_PASTE_AX = "paste_method_ax"
DEFAULTS_KEY_PASTE_CLIPBOARD = "paste_method_clipboard"
DEFAULTS_KEY_HISTORY = "transcription_history"
DEFAULTS_KEY_MAX_TIME = "max_time"
DEFAULTS_KEY_MODEL = "model"
DEFAULTS_KEY_LANGUAGE = "language"
DEFAULTS_KEY_PRIMARY_HOTKEY = "primary_hotkey"
DEFAULTS_KEY_SECONDARY_HOTKEY = "secondary_hotkey"
DEFAULTS_KEY_RECORDING_NOTIFICATION = "recording_notification"
DEFAULTS_KEY_RECORDING_OVERLAY = "recording_overlay"
DEFAULTS_KEY_INPUT_DEVICE = "input_device_name"
MAX_HISTORY_SIZE = 20
HISTORY_DISPLAY_LENGTH = 100
CGEVENT_UNICODE_CHUNK_SIZE = 20
CGEVENT_CHUNK_DELAY = 0.005
CLIPBOARD_RESTORE_DELAY = 0.15
KNOWN_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "продолжение следует",
    "продолжение следует...",
    "спасибо за внимание",
    "спасибо за просмотр",
}
LOGGER = logging.getLogger(__name__)


def _load_defaults_bool(key, fallback):
    """Читает булево значение из NSUserDefaults.

    Если ключ ещё не был записан, возвращает fallback.

    Args:
        key: Строковый ключ в NSUserDefaults.
        fallback: Значение по умолчанию, если ключ отсутствует.

    Returns:
        Сохранённое значение или fallback.
    """
    defaults = NSUserDefaults.standardUserDefaults()
    if defaults.objectForKey_(key) is None:
        return fallback
    return bool(defaults.boolForKey_(key))


def _save_defaults_bool(key, value):
    """Сохраняет булево значение в NSUserDefaults.

    Args:
        key: Строковый ключ.
        value: Булево значение для сохранения.
    """
    NSUserDefaults.standardUserDefaults().setBool_forKey_(bool(value), key)


def _load_defaults_list(key):
    """Читает список строк из NSUserDefaults.

    Args:
        key: Строковый ключ.

    Returns:
        Список строк или пустой список, если ключ отсутствует.
    """
    defaults = NSUserDefaults.standardUserDefaults()
    value = defaults.arrayForKey_(key)
    if value is None:
        return []
    return [str(item) for item in value]


def _save_defaults_list(key, value):
    """Сохраняет список строк в NSUserDefaults.

    Args:
        key: Строковый ключ.
        value: Список строк для сохранения.
    """
    NSUserDefaults.standardUserDefaults().setObject_forKey_(list(value), key)


def _load_defaults_str(key, fallback=None):
    """Читает строку из NSUserDefaults.

    Args:
        key: Строковый ключ.
        fallback: Значение по умолчанию, если ключ отсутствует.

    Returns:
        Сохранённая строка или fallback.
    """
    defaults = NSUserDefaults.standardUserDefaults()
    value = defaults.stringForKey_(key)
    if value is None:
        return fallback
    return str(value)


def _save_defaults_str(key, value):
    """Сохраняет строку в NSUserDefaults. При value=None удаляет ключ.

    Args:
        key: Строковый ключ.
        value: Строка для сохранения или None для удаления.
    """
    defaults = NSUserDefaults.standardUserDefaults()
    if value is None:
        defaults.removeObjectForKey_(key)
    else:
        defaults.setObject_forKey_(str(value), key)


def _load_defaults_optional_float(key, fallback):
    """Читает необязательное числовое значение из NSUserDefaults.

    Значение хранится как строка: пустая строка означает None (без лимита),
    числовая строка преобразуется во float. Отсутствие ключа возвращает fallback.

    Args:
        key: Строковый ключ.
        fallback: Значение по умолчанию, если ключ отсутствует.

    Returns:
        float, None или fallback.
    """
    raw = _load_defaults_str(key)
    if raw is None:
        return fallback
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return fallback


def _save_defaults_optional_float(key, value):
    """Сохраняет необязательное числовое значение в NSUserDefaults.

    None сохраняется как пустая строка, числовое значение — как строка числа.

    Args:
        key: Строковый ключ.
        value: float или None.
    """
    _save_defaults_str(key, "" if value is None else str(value))


class MaxLevelFilter(logging.Filter):
    """Пропускает записи не выше заданного уровня логирования."""

    def __init__(self, level):
        """Сохраняет максимальный уровень логов для фильтрации."""
        super().__init__()
        self.level = level

    def filter(self, record):
        """Возвращает True, если запись не превышает допустимый уровень."""
        return record.levelno < self.level


def setup_logging():
    """Настраивает консольное и файловое логирование приложения."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    stdout_handler = logging.handlers.RotatingFileHandler(
        LOG_DIR / "stdout.log",
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    stdout_handler.setLevel(logging.INFO)
    stdout_handler.addFilter(MaxLevelFilter(logging.ERROR))
    stdout_handler.setFormatter(formatter)

    stderr_handler = logging.handlers.RotatingFileHandler(
        LOG_DIR / "stderr.log",
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    stderr_handler.setLevel(logging.ERROR)
    stderr_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(stdout_handler)
    root_logger.addHandler(stderr_handler)


def looks_like_hallucination(text):
    """Проверяет, похож ли результат на типичную галлюцинацию Whisper."""
    return text.strip().lower() in KNOWN_HALLUCINATIONS


class DiagnosticsStore:
    """Изолирует сохранение диагностических артефактов от основного runtime-кода."""

    def __init__(self, root_dir=LOG_DIR, enabled=True, max_artifacts=MAX_DEBUG_ARTIFACTS):
        """Создает хранилище диагностических файлов.

        Args:
            root_dir: Корневая директория логов и артефактов.
            enabled: Нужно ли сохранять диагностические файлы.
            max_artifacts: Сколько последних наборов артефактов хранить.
        """
        self.root_dir = Path(root_dir)
        self.enabled = enabled
        self.max_artifacts = max_artifacts

    @property
    def recordings_dir(self):
        """Возвращает путь к папке с диагностическими аудиозаписями."""
        return self.root_dir / "recordings"

    @property
    def transcriptions_dir(self):
        """Возвращает путь к папке с диагностическими транскрипциями."""
        return self.root_dir / "transcriptions"

    def artifact_stem(self):
        """Возвращает уникальное имя группы диагностических файлов."""
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        milliseconds = int((time.time() % 1) * 1000)
        return f"{timestamp}-{milliseconds:03d}"

    def _cleanup_directory(self, directory):
        """Оставляет только последние диагностические файлы в указанной директории."""
        stems_to_mtime = {}
        for path in directory.iterdir():
            if path.is_file():
                stems_to_mtime[path.stem] = max(stems_to_mtime.get(path.stem, 0.0), path.stat().st_mtime)

        sorted_stems = sorted(stems_to_mtime.items(), key=lambda item: item[1], reverse=True)
        stems_to_keep = {stem for stem, _mtime in sorted_stems[: self.max_artifacts]}

        for old_file in directory.iterdir():
            if old_file.is_file() and old_file.stem not in stems_to_keep:
                old_file.unlink(missing_ok=True)

    def build_audio_diagnostics(self, audio_data, language):
        """Собирает компактную диагностику входного аудиосигнала."""
        audio_duration_seconds = len(audio_data) / 16000
        rms_energy = float(np.sqrt(np.mean(audio_data**2)))
        peak_amplitude = float(np.max(np.abs(audio_data))) if len(audio_data) else 0.0
        return {
            "language": language,
            "duration_seconds": audio_duration_seconds,
            "rms_energy": rms_energy,
            "peak_amplitude": peak_amplitude,
            "silence_threshold": SILENCE_RMS_THRESHOLD,
            "hallucination_threshold": HALLUCINATION_RMS_THRESHOLD,
            "sample_rate": 16000,
            "samples": len(audio_data),
            "first_samples": audio_data[:16].tolist(),
        }

    def save_audio_recording(self, stem, audio_data, diagnostics):
        """Сохраняет аудиозапись и метаданные, если диагностика включена."""
        if not self.enabled:
            return None

        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        wav_path = self.recordings_dir / f"{stem}.wav"
        with wave.open(str(wav_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            pcm_data = np.clip(audio_data * 32768.0, -32768, 32767).astype(np.int16)
            wav_file.writeframes(pcm_data.tobytes())

        metadata_path = self.recordings_dir / f"{stem}.json"
        metadata_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
        self._cleanup_directory(self.recordings_dir)
        return wav_path

    def save_transcription_artifacts(self, stem, diagnostics, result=None, text="", error_message=None):
        """Сохраняет результат распознавания и метаданные, если диагностика включена."""
        if not self.enabled:
            return None

        self.transcriptions_dir.mkdir(parents=True, exist_ok=True)
        payload = {"diagnostics": diagnostics, "text": text, "error": error_message, "result": result}
        json_path = self.transcriptions_dir / f"{stem}.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

        text_path = self.transcriptions_dir / f"{stem}.txt"
        text_path.write_text(text, encoding="utf-8")

        self._cleanup_directory(self.transcriptions_dir)
        return json_path


def notify_user(title, message):
    """Показывает системное уведомление macOS.

    Args:
        title: Заголовок уведомления.
        message: Основной текст уведомления.
    """
    try:
        rumps.notification(title, "", message)
    except Exception:
        LOGGER.exception("❌ Не удалось показать системное уведомление macOS")


def open_system_settings(url):
    """Открывает нужный раздел System Settings по специальной ссылке macOS."""
    if platform.system() != "Darwin":
        return False

    try:
        settings_url = NSURL.URLWithString_(url)
        return bool(AppKit.NSWorkspace.sharedWorkspace().openURL_(settings_url))
    except Exception:
        LOGGER.exception("❌ Не удалось открыть System Settings: %s", url)
        return False


def frontmost_application_info():
    """Возвращает краткую информацию о текущем активном приложении."""
    try:
        workspace = AppKit.NSWorkspace.sharedWorkspace()
        application = workspace.frontmostApplication()
        if application is None:
            return None

        return {
            "name": str(application.localizedName() or ""),
            "bundle_id": str(application.bundleIdentifier() or ""),
            "pid": int(application.processIdentifier()),
        }
    except Exception:
        LOGGER.exception("❌ Не удалось определить активное приложение")
        return None


def is_accessibility_trusted():
    """Проверяет, выдан ли процессу доступ к Accessibility на macOS.

    Returns:
        True, если приложение может использовать глобальные события клавиатуры,
        иначе False.
    """
    if platform.system() != "Darwin":
        return True

    try:
        return permission_preflight_status("AXIsProcessTrusted") is not False
    except Exception:
        LOGGER.exception("❌ Не удалось проверить статус Accessibility")
        return True


def permission_preflight_status(function_name):
    """Вызывает preflight-функцию из ApplicationServices, если она доступна.

    Args:
        function_name: Имя C-функции из ApplicationServices.

    Returns:
        True, False или None, если статус нельзя определить.
    """
    if platform.system() != "Darwin":
        return True

    try:
        application_services = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        preflight_function = getattr(application_services, function_name, None)
        if preflight_function is None:
            return None
        preflight_function.restype = ctypes.c_bool
        return bool(preflight_function())
    except Exception:
        LOGGER.exception("❌ Не удалось проверить статус разрешения %s", function_name)
        return None


def get_accessibility_status():
    """Возвращает статус доступа к Accessibility."""
    return permission_preflight_status("AXIsProcessTrusted")


def get_input_monitoring_status():
    """Возвращает статус доступа к Input Monitoring."""
    return permission_preflight_status("CGPreflightListenEventAccess")


def request_accessibility_permission():
    """Запрашивает Accessibility через системный диалог macOS.

    Вызывает AXIsProcessTrustedWithOptions с kAXTrustedCheckOptionPrompt=True,
    чтобы macOS показала пользователю диалог с предложением открыть настройки.

    Returns:
        True, если разрешение уже выдано, False если нужно выдать вручную.
    """
    if platform.system() != "Darwin":
        return True

    try:
        application_services = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        options = NSDictionary.dictionaryWithObject_forKey_(True, "AXTrustedCheckOptionPrompt")
        request_function = getattr(application_services, "AXIsProcessTrustedWithOptions", None)
        if request_function is None:
            LOGGER.warning("⚠️ AXIsProcessTrustedWithOptions не найдена")
            return False

        request_function.restype = ctypes.c_bool
        request_function.argtypes = [ctypes.c_void_p]
        result = bool(request_function(objc.pyobjc_id(options)))
    except Exception:
        LOGGER.exception("❌ Не удалось запросить Accessibility")
        return False
    else:
        return result


def request_input_monitoring_permission():
    """Запрашивает Input Monitoring через системный диалог macOS.

    Вызывает CGRequestListenEventAccess, чтобы macOS показала пользователю
    диалог с предложением открыть настройки Input Monitoring.

    Returns:
        True, если разрешение уже выдано, False если нужно выдать вручную.
    """
    if platform.system() != "Darwin":
        return True

    try:
        request_function = getattr(Quartz, "CGRequestListenEventAccess", None)
        if request_function is None:
            LOGGER.warning("⚠️ CGRequestListenEventAccess не найдена")
            return False
        return bool(request_function())
    except Exception:
        LOGGER.exception("❌ Не удалось запросить Input Monitoring")
        return False


def permission_label(status):
    """Преобразует булев статус разрешения в строку для меню.

    Args:
        status: True, False или None.

    Returns:
        Строковое значение статуса.
    """
    if status is True:
        return PERMISSION_GRANTED
    if status is False:
        return PERMISSION_DENIED
    return PERMISSION_UNKNOWN


def warn_missing_accessibility_permission():
    """Показывает пользователю предупреждение об отсутствии Accessibility-доступа."""
    message = (
        "Нет доступа к Accessibility для MLX Whisper Dictation. "
        "Без него не будут работать глобальный хоткей и вставка текста. "
        "Откройте System Settings -> Privacy & Security -> Accessibility и включите приложение заново."
    )
    LOGGER.error("🔐 %s", message)
    open_system_settings(ACCESSIBILITY_SETTINGS_URL)
    notify_user("MLX Whisper Dictation", message)


def warn_missing_input_monitoring_permission():
    """Показывает пользователю предупреждение об отсутствии Input Monitoring."""
    message = (
        "Нет доступа к Input Monitoring для MLX Whisper Dictation. "
        "Без него macOS может блокировать глобальный хоткей или синтетический ввод. "
        "Откройте System Settings -> Privacy & Security -> Input Monitoring и включите приложение заново."
    )
    LOGGER.error("🔐 %s", message)
    open_system_settings(INPUT_MONITORING_SETTINGS_URL)
    notify_user("MLX Whisper Dictation", message)


KEY_NAME_ALIASES = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "option": "alt",
    "opt": "alt",
    "shift": "shift",
    "cmd": "cmd",
    "command": "cmd",
    "meta": "cmd",
    "super": "cmd",
}


def normalize_key_name(raw_name):
    """Нормализует имя клавиши к каноническому виду.

    Поддерживает человекочитаемые алиасы (Ctrl, Control, Option, Command)
    и приводит регистр к нижнему.

    Args:
        raw_name: Строковое имя клавиши, например `Ctrl`, `cmd_l` или `T`.

    Returns:
        Нормализованное имя клавиши.
    """
    lowered = raw_name.strip().lower()
    alias = KEY_NAME_ALIASES.get(lowered)
    return alias if alias is not None else lowered


def parse_key(key_name):
    """Преобразует строковое имя клавиши в объект pynput.

    Args:
        key_name: Имя клавиши, например `cmd_l`, `alt` или `space`.

    Returns:
        Объект клавиши или код символа, который понимает pynput.
    """
    return getattr(keyboard.Key, key_name, keyboard.KeyCode(char=key_name))


def normalize_key_combination(key_combination):
    """Нормализует строку комбинации клавиш к внутреннему формату.

    Args:
        key_combination: Строка вида `cmd_l+alt` или `Command+Option+space`.

    Returns:
        Нормализованная строка комбинации клавиш.

    Raises:
        ValueError: Если в комбинации меньше двух клавиш.
    """
    parts = [normalize_key_name(part) for part in key_combination.split("+") if part.strip()]
    if len(parts) < MIN_HOTKEY_PARTS:
        raise ValueError("Комбинация клавиш должна содержать как минимум две клавиши.")
    return "+".join(parts)


def parse_key_combination(key_combination):
    """Разбирает строку с комбинацией клавиш.

    Args:
        key_combination: Строка вида `cmd_l+alt`, `ctrl+shift+alt+t`
            или `Ctrl+Shift+Alt+T`.

    Returns:
        Кортеж объектов клавиш в том порядке, в котором они указаны.

    Raises:
        ValueError: Если в комбинации меньше двух клавиш.
    """
    parts = normalize_key_combination(key_combination).split("+")
    return tuple(parse_key(part) for part in parts)


def format_max_time_status(max_time):
    """Преобразует лимит длительности записи в строку для меню.

    Args:
        max_time: Максимальная длительность записи в секундах.

    Returns:
        Человекочитаемая строка ограничения.
    """
    if max_time is None:
        return "без лимита"
    if float(max_time).is_integer():
        return f"{int(max_time)} с"
    return f"{max_time} с"


def microphone_menu_title(device_info):
    """Формирует подпись микрофона для меню приложения."""
    name = str(device_info.get("name", "Неизвестное устройство"))
    return f"[{device_info['index']}] {name}"


def list_input_devices():
    """Возвращает список доступных устройств ввода из PyAudio."""
    audio_interface = pyaudio.PyAudio()
    devices = []
    try:
        default_input = None
        try:
            default_info = audio_interface.get_default_input_device_info()
        except Exception:
            default_info = None
        if default_info is not None:
            default_input = int(default_info.get("index", -1))

        for device_index in range(audio_interface.get_device_count()):
            info = audio_interface.get_device_info_by_index(device_index)
            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            normalized = {
                "index": int(info.get("index", device_index)),
                "name": str(info.get("name", f"Input {device_index}")),
                "max_input_channels": int(info.get("maxInputChannels", 0)),
                "default_sample_rate": float(info.get("defaultSampleRate", 16000.0)),
                "is_default": int(info.get("index", device_index)) == default_input,
            }
            devices.append(normalized)
    finally:
        audio_interface.terminate()

    devices.sort(key=lambda item: (not item["is_default"], item["index"]))
    return devices


def hotkey_name_matches(expected_name, actual_name):
    """Проверяет, считаются ли два строковых имени клавиш эквивалентными.

    Args:
        expected_name: Имя клавиши из конфигурации хоткея.
        actual_name: Имя клавиши, полученное из системного события.

    Returns:
        True, если клавиши эквивалентны.
    """
    equivalent_names = {
        "alt": {"alt", "alt_l", "alt_r"},
        "alt_l": {"alt", "alt_l"},
        "alt_r": {"alt", "alt_r"},
        "shift": {"shift", "shift_l", "shift_r"},
        "shift_l": {"shift", "shift_l"},
        "shift_r": {"shift", "shift_r"},
        "ctrl": {"ctrl", "ctrl_l", "ctrl_r"},
        "ctrl_l": {"ctrl", "ctrl_l"},
        "ctrl_r": {"ctrl", "ctrl_r"},
        "cmd": {"cmd", "cmd_l", "cmd_r"},
        "cmd_l": {"cmd", "cmd_l"},
        "cmd_r": {"cmd", "cmd_r"},
    }
    return bool(equivalent_names.get(expected_name, {expected_name}) & equivalent_names.get(actual_name, {actual_name}))


def format_hotkey_status(key_combination=None, *, use_double_cmd=False):
    """Преобразует настройку хоткея в строку для меню.

    Args:
        key_combination: Строка комбинации клавиш.
        use_double_cmd: Флаг режима двойного нажатия правой Command.

    Returns:
        Человекочитаемая строка хоткея.
    """
    if use_double_cmd:
        return "двойное нажатие правой ⌘"

    display_names = {
        "cmd": "⌘",
        "cmd_l": "левая ⌘",
        "cmd_r": "правая ⌘",
        "alt": "⌥",
        "alt_l": "левая ⌥",
        "alt_r": "правая ⌥",
        "shift": "⇧",
        "shift_l": "левая ⇧",
        "shift_r": "правая ⇧",
        "ctrl": "⌃",
        "ctrl_l": "левая ⌃",
        "ctrl_r": "правая ⌃",
        "space": "Space",
    }
    parts = [normalize_key_name(part) for part in (key_combination or "").split("+") if part.strip()]
    return " + ".join(display_names[part] if part in display_names else part.upper() for part in parts)


class SpeechTranscriber:
    """Распознает аудио и вставляет текст в активное приложение.

    Attributes:
        pykeyboard: Контроллер клавиатуры pynput для вставки текста.
        diagnostics_store: Изолированное хранилище диагностических артефактов.
        model_name: Имя или путь к модели MLX Whisper.
        paste_cgevent_enabled: Включён ли метод прямого ввода через CGEvent Unicode.
        paste_ax_enabled: Включён ли метод ввода через Accessibility API.
        paste_clipboard_enabled: Включён ли метод ввода через буфер обмена (Cmd+V).
        history: Список ранее распознанных текстов.
        history_callback: Callback для уведомления UI об изменении истории.
    """

    def __init__(self, model_name, diagnostics_store=None):
        """Создает объект распознавания.

        Args:
            model_name: Имя модели Hugging Face или локальный путь к модели.
            diagnostics_store: Необязательное хранилище диагностических файлов.
        """
        self.pykeyboard = keyboard.Controller()
        self.diagnostics_store = diagnostics_store or DiagnosticsStore()
        self.model_name = model_name
        self.paste_cgevent_enabled = _load_defaults_bool(DEFAULTS_KEY_PASTE_CGEVENT, fallback=True)
        self.paste_ax_enabled = _load_defaults_bool(DEFAULTS_KEY_PASTE_AX, fallback=False)
        self.paste_clipboard_enabled = _load_defaults_bool(DEFAULTS_KEY_PASTE_CLIPBOARD, fallback=False)
        self.history = _load_defaults_list(DEFAULTS_KEY_HISTORY)
        self.history_callback = None

    def _copy_text_to_clipboard(self, text):
        """Копирует текст в системный буфер обмена.

        Args:
            text: Текст для сохранения в буфере обмена.
        """
        appkit = cast("Any", AppKit)
        pasteboard = appkit.NSPasteboard.generalPasteboard()
        pasteboard.clearContents()
        pasteboard.setString_forType_(text, appkit.NSPasteboardTypeString)

    def _read_clipboard(self):
        """Читает текстовое содержимое из системного буфера обмена.

        Returns:
            Текст из буфера обмена или None, если буфер пуст.
        """
        appkit = cast("Any", AppKit)
        pasteboard = appkit.NSPasteboard.generalPasteboard()
        return pasteboard.stringForType_(appkit.NSPasteboardTypeString)

    def _type_text_via_cgevent(self, text):
        """Вставляет текст через отправку Unicode-символов посредством CGEvent.

        Разбивает текст на пакеты и отправляет каждый пакет как пару
        keyDown/keyUp событий с прикреплённой Unicode-строкой.
        Не трогает буфер обмена.

        Args:
            text: Текст для ввода.

        Raises:
            RuntimeError: Если не удалось создать источник событий.
        """
        time.sleep(0.05)
        active_app = frontmost_application_info()
        if active_app is not None:
            LOGGER.info(
                "⌨️ CGEvent Unicode ввод в приложение: name=%s, bundle_id=%s, pid=%s",
                active_app["name"],
                active_app["bundle_id"],
                active_app["pid"],
            )

        event_source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
        if event_source is None:
            raise RuntimeError("Не удалось создать источник системных keyboard events")

        for i in range(0, len(text), CGEVENT_UNICODE_CHUNK_SIZE):
            chunk = text[i : i + CGEVENT_UNICODE_CHUNK_SIZE]

            event_down = Quartz.CGEventCreateKeyboardEvent(event_source, 0, True)
            if event_down is None:
                raise RuntimeError("Не удалось создать keyDown event для CGEvent Unicode ввода")
            Quartz.CGEventKeyboardSetUnicodeString(event_down, len(chunk), chunk)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event_down)

            event_up = Quartz.CGEventCreateKeyboardEvent(event_source, 0, False)
            if event_up is None:
                raise RuntimeError("Не удалось создать keyUp event для CGEvent Unicode ввода")
            Quartz.CGEventKeyboardSetUnicodeString(event_up, len(chunk), chunk)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event_up)

            if i + CGEVENT_UNICODE_CHUNK_SIZE < len(text):
                time.sleep(CGEVENT_CHUNK_DELAY)

    def _insert_text_via_ax(self, text):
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
        import HIServices  # noqa: PLC0415

        system_wide = HIServices.AXUIElementCreateSystemWide()

        err, focused_element = HIServices.AXUIElementCopyAttributeValue(
            system_wide, HIServices.kAXFocusedUIElementAttribute, None
        )
        if err != 0 or focused_element is None:
            raise RuntimeError(f"Не удалось получить сфокусированный UI-элемент (AXError={err})")

        err = HIServices.AXUIElementSetAttributeValue(
            focused_element, HIServices.kAXSelectedTextAttribute, text
        )
        if err != 0:
            raise RuntimeError(f"Не удалось записать текст через AX API (AXError={err})")

    def _paste_via_clipboard(self, text):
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
            self._copy_text_to_clipboard(text)
            self._send_cmd_v()
            time.sleep(CLIPBOARD_RESTORE_DELAY)
        finally:
            if old_clipboard is not None:
                try:
                    self._copy_text_to_clipboard(old_clipboard)
                    LOGGER.debug("📋 Буфер обмена восстановлен")
                except Exception:
                    LOGGER.exception("⚠️ Не удалось восстановить буфер обмена")
            else:
                LOGGER.debug("📋 Предыдущее содержимое буфера было пустым, восстановление не требуется")

    def _send_cmd_v(self):
        """Отправляет системные keyboard events для Cmd+V."""
        time.sleep(0.05)
        active_app = frontmost_application_info()
        if active_app is not None:
            LOGGER.info(
                "🎤 Пытаюсь вставить в активное приложение: name=%s, bundle_id=%s, pid=%s",
                active_app["name"],
                active_app["bundle_id"],
                active_app["pid"],
            )

        event_source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
        if event_source is None:
            raise RuntimeError("Не удалось создать источник системных keyboard events")

        command_down = Quartz.CGEventCreateKeyboardEvent(event_source, KEYCODE_COMMAND, True)
        paste_down = Quartz.CGEventCreateKeyboardEvent(event_source, KEYCODE_V, True)
        paste_up = Quartz.CGEventCreateKeyboardEvent(event_source, KEYCODE_V, False)
        command_up = Quartz.CGEventCreateKeyboardEvent(event_source, KEYCODE_COMMAND, False)

        if not all((command_down, paste_down, paste_up, command_up)):
            raise RuntimeError("Не удалось создать keyboard events для Cmd+V")

        Quartz.CGEventSetFlags(command_down, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventSetFlags(paste_down, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventSetFlags(paste_up, Quartz.kCGEventFlagMaskCommand)

        Quartz.CGEventPost(Quartz.kCGHIDEventTap, command_down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, paste_down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, paste_up)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, command_up)

    def _add_to_history(self, text):
        """Добавляет распознанный текст в историю.

        Вставляет текст в начало списка, обрезает до MAX_HISTORY_SIZE,
        сохраняет в NSUserDefaults и вызывает callback для обновления UI.

        Args:
            text: Распознанный текст.
        """
        self.history.insert(0, text)
        self.history = self.history[:MAX_HISTORY_SIZE]
        _save_defaults_list(DEFAULTS_KEY_HISTORY, self.history)
        LOGGER.debug("📜 Текст добавлен в историю (%d записей)", len(self.history))
        if self.history_callback is not None:
            try:
                self.history_callback()
            except Exception:
                LOGGER.exception("⚠️ Ошибка в history_callback")

    def _run_transcription(self, audio_data, language):
        """Запускает один проход распознавания с заданными параметрами языка."""
        return mlx_whisper.transcribe(
            audio_data,
            language=language,
            path_or_hf_repo=self.model_name,
            condition_on_previous_text=False,
            hallucination_silence_threshold=2.0,
        )

    def transcribe(self, audio_data, language=None):
        """Распознает аудио и вставляет результат в активное приложение.

        Args:
            audio_data: Массив с аудио в формате float32.
            language: Необязательный код языка для улучшения распознавания.
        """
        stem = self.diagnostics_store.artifact_stem()
        diagnostics = self.diagnostics_store.build_audio_diagnostics(audio_data, language)
        audio_duration_seconds = diagnostics["duration_seconds"]
        rms_energy = diagnostics["rms_energy"]
        peak_amplitude = diagnostics["peak_amplitude"]
        wav_path = self.diagnostics_store.save_audio_recording(stem, audio_data, diagnostics)
        if wav_path is None:
            LOGGER.info(
                "🔍 Диагностика аудио: длительность=%.2f с, RMS=%.6f, peak=%.6f, language=%s",
                audio_duration_seconds,
                rms_energy,
                peak_amplitude,
                language,
            )
        else:
            LOGGER.info(
                "🔍 Диагностика аудио: длительность=%.2f с, RMS=%.6f, peak=%.6f, language=%s, wav=%s",
                audio_duration_seconds,
                rms_energy,
                peak_amplitude,
                language,
                wav_path,
            )
        if audio_duration_seconds < SHORT_AUDIO_WARNING_SECONDS:
            LOGGER.warning("⚠️ Аудио короткое (%.2f с), но распознавание всё равно будет запущено", audio_duration_seconds)
        if rms_energy < SILENCE_RMS_THRESHOLD:
            LOGGER.warning(
                "🔇 Аудио очень тихое (RMS=%.6f < %.4f), но распознавание всё равно будет запущено",
                rms_energy,
                SILENCE_RMS_THRESHOLD,
            )

        try:
            result = self._run_transcription(audio_data, language)
        except Exception:
            LOGGER.exception("❌ Ошибка распознавания")
            self.diagnostics_store.save_transcription_artifacts(stem, diagnostics, error_message="Ошибка распознавания")
            notify_user(
                "MLX Whisper Dictation",
                "Ошибка распознавания. Смотрите stderr.log.",
            )
            return

        text = str(result.get("text", "")).strip()
        LOGGER.info("🧠 Первый проход распознавания завершен, длина текста=%s, текст=%r", len(text), text[:120])

        if not text and language is not None:
            LOGGER.info("🔄 Первый проход вернул пустой результат, повторяю распознавание без фиксированного языка")
            try:
                result = self._run_transcription(audio_data, None)
            except Exception:
                LOGGER.exception("❌ Ошибка повторного распознавания без языка")
            else:
                text = str(result.get("text", "")).strip()
                LOGGER.info("🧠 Повторный проход завершен, длина текста=%s, текст=%r", len(text), text[:120])

        self.diagnostics_store.save_transcription_artifacts(stem, diagnostics, result=result, text=text)

        if not text:
            LOGGER.warning("⚠️ Результат распознавания пустой")
            notify_user(
                "MLX Whisper Dictation",
                "Речь не распознана. Проверьте микрофон, уровень сигнала и попробуйте еще раз.",
            )
            return

        if looks_like_hallucination(text) and rms_energy < HALLUCINATION_RMS_THRESHOLD:
            LOGGER.warning("👻 Отброшен вероятный галлюцинаторный результат: %r", text)

        # Сохраняем текст в историю независимо от метода вставки
        self._add_to_history(text)

        # Проверяем разрешения macOS, необходимые для всех методов автовставки
        if not is_accessibility_trusted():
            LOGGER.warning("🔐 Перед вставкой нет доступа к Accessibility, повторно запрашиваю разрешение")
            request_accessibility_permission()
            time.sleep(0.2)

        if get_input_monitoring_status() is not True:
            LOGGER.warning("🔐 Перед вставкой нет доступа к Input Monitoring, повторно запрашиваю разрешение")
            request_input_monitoring_permission()
            time.sleep(0.2)

        if not is_accessibility_trusted():
            warn_missing_accessibility_permission()
            notify_user(
                "MLX Whisper Dictation",
                "Текст распознан и сохранён в историю. Вставьте его вручную, потому что у приложения нет доступа к Accessibility.",
            )
            return

        if get_input_monitoring_status() is False:
            warn_missing_input_monitoring_permission()
            notify_user(
                "MLX Whisper Dictation",
                "Текст распознан и сохранён в историю. Вставьте его вручную, потому что macOS не дала доступ к Input Monitoring.",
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
            notify_user(
                "MLX Whisper Dictation",
                "Текст распознан и сохранён в историю. Включите хотя бы один метод вставки в меню приложения.",
            )
            return

        inserted = False
        for method_name, method_fn in methods:
            try:
                method_fn(text)
                LOGGER.info("✅ Текст вставлен через: %s", method_name)
                inserted = True
                break
            except Exception:
                LOGGER.exception("⚠️ Метод «%s» не сработал", method_name)

        if not inserted:
            notify_user(
                "MLX Whisper Dictation",
                "Не удалось вставить текст автоматически. Текст доступен в «📋 История текста» в меню приложения.",
            )


class Recorder:
    """Записывает звук с микрофона и передает его в распознавание.

    Attributes:
        recording: Флаг активной записи.
        transcriber: Объект распознавания, который обрабатывает аудио.
    """

    def __init__(self, transcriber):
        """Создает объект записи.

        Args:
            transcriber: Экземпляр SpeechTranscriber для обработки записанного аудио.
        """
        self.recording = False
        self.cancelled = False
        self.transcriber = transcriber
        self.status_callback = None
        self.permission_callback = None
        self.input_device_index = None
        self.input_device_name = "системный по умолчанию"

    def set_status_callback(self, status_callback):
        """Регистрирует callback для обновления UI-статуса.

        Args:
            status_callback: Функция, принимающая строковый статус.
        """
        self.status_callback = status_callback

    def _set_status(self, status):
        """Передает новый статус во внешний callback.

        Args:
            status: Идентификатор состояния приложения.
        """
        if self.status_callback is not None:
            self.status_callback(status)

    def set_permission_callback(self, permission_callback):
        """Регистрирует callback для обновления статусов разрешений.

        Args:
            permission_callback: Функция, принимающая имя разрешения и его статус.
        """
        self.permission_callback = permission_callback

    def _set_permission_status(self, permission_name, status):
        """Передает обновленный статус разрешения во внешний callback.

        Args:
            permission_name: Имя разрешения.
            status: Булев статус разрешения.
        """
        if self.permission_callback is not None:
            self.permission_callback(permission_name, status)

    def set_input_device(self, device_info=None):
        """Сохраняет выбранное устройство ввода для последующей записи."""
        if device_info is None:
            self.input_device_index = None
            self.input_device_name = "системный по умолчанию"
            return

        self.input_device_index = int(device_info["index"])
        self.input_device_name = str(device_info["name"])

    def start(self, language=None):
        """Запускает запись в отдельном потоке.

        Args:
            language: Необязательный код языка для последующего распознавания.
        """
        thread = threading.Thread(target=self._record_impl, args=(language,))
        thread.daemon = True
        thread.start()

    def stop(self):
        """Останавливает активную запись."""
        self.recording = False

    def cancel(self):
        """Отменяет запись без последующего распознавания.

        Устанавливает флаг cancelled, чтобы _record_impl пропустил
        этап транскрибирования и сразу вернул состояние в idle.
        """
        self.cancelled = True
        self.recording = False

    def _record_impl(self, language):
        """Выполняет запись, конвертацию аудио и запуск распознавания.

        Args:
            language: Необязательный код языка для последующего распознавания.
        """
        self.recording = True
        self.cancelled = False
        frames_per_buffer = 1024
        audio_interface = pyaudio.PyAudio()
        stream = None
        frames = []

        try:
            LOGGER.info(
                "🎙️ Открываю поток записи: input_device_index=%s, input_device_name=%s",
                self.input_device_index,
                self.input_device_name,
            )
            stream = audio_interface.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=16000,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=self.input_device_index,
            )
            self._set_permission_status("microphone", True)

            while self.recording:
                data = stream.read(frames_per_buffer, exception_on_overflow=False)
                frames.append(data)
        except Exception:
            self._set_permission_status("microphone", False)
            LOGGER.exception("❌ Ошибка записи")
            notify_user(
                "MLX Whisper Dictation",
                "Ошибка записи с микрофона. Смотрите stderr.log.",
            )
            return
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            audio_interface.terminate()

        if not frames:
            LOGGER.warning("⚠️ Запись остановлена без захваченных аудиофреймов")
            self._set_status(STATUS_IDLE)
            return

        if self.cancelled:
            self.cancelled = False
            LOGGER.info("❌ Запись отменена, аудио отброшено (фреймов=%s)", len(frames))
            self._set_status(STATUS_IDLE)
            return

        audio_data = np.frombuffer(b"".join(frames), dtype=np.int16)
        audio_data_fp32 = audio_data.astype(np.float32) / 32768.0
        LOGGER.info(
            "✅ Запись завершена: фреймов=%s, сэмплов=%s, длительность=%.2f с",
            len(frames),
            len(audio_data_fp32),
            len(audio_data_fp32) / 16000,
        )
        self._set_status(STATUS_TRANSCRIBING)
        self.transcriber.transcribe(audio_data_fp32, language)
        self._set_status(STATUS_IDLE)


MODIFIER_KEYCODES_MAP = {
    54: "cmd_r",
    55: "cmd_l",
    56: "shift_l",
    58: "alt_l",
    59: "ctrl_l",
    60: "shift_r",
    61: "alt_r",
    62: "ctrl_r",
}

MODIFIER_FLAG_MASKS = {
    "alt_l": 0x00080000,
    "alt_r": 0x00080000,
    "ctrl_l": 0x00040000,
    "ctrl_r": 0x00040000,
    "shift_l": 0x00020000,
    "shift_r": 0x00020000,
    "cmd_l": 0x00100000,
    "cmd_r": 0x00100000,
}

_KEYCODE_ESCAPE = 53

NAMED_KEYCODES_MAP = {
    36: "enter",
    48: "tab",
    49: "space",
    51: "backspace",
    _KEYCODE_ESCAPE: "esc",
}

# ---------------------------------------------------------------------------
# Преобразование keycode → символ через Carbon UCKeyTranslate
# ---------------------------------------------------------------------------
# Используем TISCopyCurrentASCIICapableKeyboardInputSource + UCKeyTranslate,
# чтобы определять символ клавиши по физическому положению (keycode),
# а не по текущей раскладке.  Это позволяет хоткеям вроде
# control+option+` срабатывать и в русской, и в английской раскладке.
# ---------------------------------------------------------------------------

try:
    _carbon_lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Carbon.framework/Carbon")
    _cf_lib = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    )

    _tis_unicode_key_layout_data = ctypes.c_void_p.in_dll(
        _carbon_lib, "kTISPropertyUnicodeKeyLayoutData"
    )

    _TISCopyCurrentASCIICapableKeyboardInputSource = (
        _carbon_lib.TISCopyCurrentASCIICapableKeyboardInputSource
    )
    _TISCopyCurrentASCIICapableKeyboardInputSource.argtypes = []
    _TISCopyCurrentASCIICapableKeyboardInputSource.restype = ctypes.c_void_p

    _TISGetInputSourceProperty = _carbon_lib.TISGetInputSourceProperty
    _TISGetInputSourceProperty.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _TISGetInputSourceProperty.restype = ctypes.c_void_p

    _CFDataGetBytePtr = _cf_lib.CFDataGetBytePtr
    _CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
    _CFDataGetBytePtr.restype = ctypes.c_void_p

    _CFRelease = _cf_lib.CFRelease
    _CFRelease.argtypes = [ctypes.c_void_p]
    _CFRelease.restype = None

    _LMGetKbdType = _carbon_lib.LMGetKbdType
    _LMGetKbdType.argtypes = []
    _LMGetKbdType.restype = ctypes.c_uint8

    _UCKeyTranslate = _carbon_lib.UCKeyTranslate
    _UCKeyTranslate.argtypes = [
        ctypes.c_void_p,                  # keyLayoutPtr
        ctypes.c_uint16,                  # virtualKeyCode
        ctypes.c_uint16,                  # keyAction (kUCKeyActionDown = 0)
        ctypes.c_uint32,                  # modifierKeyState
        ctypes.c_uint32,                  # keyboardType
        ctypes.c_uint32,                  # keyTranslateOptions
        ctypes.POINTER(ctypes.c_uint32),  # deadKeyState
        ctypes.c_ulong,                   # maxStringLength
        ctypes.POINTER(ctypes.c_ulong),   # actualStringLength
        ctypes.c_wchar_p,                 # unicodeString
    ]
    _UCKeyTranslate.restype = ctypes.c_int32

    _CARBON_AVAILABLE = True
except Exception:
    _CARBON_AVAILABLE = False
    LOGGER.debug("⚠️ Carbon UCKeyTranslate недоступен, раскладко-независимый маппинг отключён")

_UC_KEY_ACTION_DOWN = 0
_UC_KEY_TRANSLATE_NO_DEAD_KEYS_BIT = 2


def _keycode_to_char(keycode):
    """Преобразует виртуальный keycode в символ через ASCII-совместимую раскладку.

    Использует Carbon API TISCopyCurrentASCIICapableKeyboardInputSource
    и UCKeyTranslate, чтобы получить символ, соответствующий физическому
    положению клавиши, независимо от текущей активной раскладки.

    Args:
        keycode: Виртуальный keycode клавиши macOS.

    Returns:
        Символ в нижнем регистре или None при ошибке.
    """
    if not _CARBON_AVAILABLE:
        return None
    try:
        source = _TISCopyCurrentASCIICapableKeyboardInputSource()
        if not source:
            return None
        try:
            layout_data_ref = _TISGetInputSourceProperty(
                source, _tis_unicode_key_layout_data
            )
            if not layout_data_ref:
                return None
            layout_ptr = _CFDataGetBytePtr(layout_data_ref)
            if not layout_ptr:
                return None

            dead_key_state = ctypes.c_uint32(0)
            max_length = ctypes.c_ulong(4)
            actual_length = ctypes.c_ulong(0)
            unicode_buf = ctypes.create_unicode_buffer(4)

            status = _UCKeyTranslate(
                layout_ptr,
                ctypes.c_uint16(keycode),
                ctypes.c_uint16(_UC_KEY_ACTION_DOWN),
                ctypes.c_uint32(0),
                ctypes.c_uint32(_LMGetKbdType()),
                ctypes.c_uint32(1 << _UC_KEY_TRANSLATE_NO_DEAD_KEYS_BIT),
                ctypes.byref(dead_key_state),
                max_length,
                ctypes.byref(actual_length),
                unicode_buf,
            )
            if status == 0 and actual_length.value > 0:
                return unicode_buf.value[0].lower()
        finally:
            _CFRelease(source)
    except Exception:
        LOGGER.debug("⚠️ _keycode_to_char(%s) — ошибка Carbon API", keycode, exc_info=True)
    return None


MODIFIER_DISPLAY_ORDER = ["ctrl", "ctrl_l", "ctrl_r", "alt", "alt_l", "alt_r", "shift", "shift_l", "shift_r", "cmd", "cmd_l", "cmd_r"]


def _event_key_name_static(event):
    """Извлекает имя обычной клавиши из NSEvent.

    Порядок определения:
    1. NAMED_KEYCODES_MAP — именованные клавиши (enter, tab, space, esc, …).
    2. _keycode_to_char() — символ по физическому keycode через Carbon API
       (не зависит от текущей раскладки).
    3. event.charactersIgnoringModifiers() — fallback, зависит от раскладки.
    """
    key_code = int(event.keyCode())
    if key_code in NAMED_KEYCODES_MAP:
        return NAMED_KEYCODES_MAP[key_code]
    char = _keycode_to_char(key_code)
    if char:
        return char
    characters = str(event.charactersIgnoringModifiers() or "").lower()
    return characters[:1] if characters else ""


def capture_hotkey_combination(title, message, current_combination=""):
    """Открывает модальное окно для захвата комбинации клавиш по нажатию.

    Показывает NSAlert с текстовым полем, которое отображает текущую
    комбинацию по мере нажатия клавиш. Пользователь нажимает модификаторы
    и обычную клавишу, комбинация фиксируется и показывается в поле.

    Args:
        title: Заголовок диалогового окна.
        message: Подсказка для пользователя.
        current_combination: Текущая комбинация для отображения по умолчанию.

    Returns:
        Нормализованную строку комбинации клавиш или None, если отменено.
    """
    appkit = cast("Any", AppKit)

    captured_parts = []
    pressed_modifiers = set()
    confirmed_combination = [None]

    alert = appkit.NSAlert.alloc().init()
    alert.setMessageText_(title)
    alert.setInformativeText_(message)
    alert.addButtonWithTitle_("Применить")
    alert.addButtonWithTitle_("Отмена")

    input_field = appkit.NSTextField.alloc().initWithFrame_(((0, 0), (280, 24)))
    input_field.setStringValue_(format_hotkey_status(current_combination) if current_combination else "")
    input_field.setEditable_(False)
    input_field.setSelectable_(False)
    input_field.setAlignment_(appkit.NSTextAlignmentCenter)
    font = appkit.NSFont.systemFontOfSize_(14)
    input_field.setFont_(font)
    alert.setAccessoryView_(input_field)

    def _update_display():
        """Обновляет текстовое поле с текущей комбинацией."""
        if captured_parts:
            combo = "+".join(captured_parts)
            input_field.setStringValue_(format_hotkey_status(combo))
        elif pressed_modifiers:
            sorted_mods = sorted(pressed_modifiers, key=lambda m: MODIFIER_DISPLAY_ORDER.index(m) if m in MODIFIER_DISPLAY_ORDER else 99)
            combo = "+".join(sorted_mods)
            input_field.setStringValue_(format_hotkey_status(combo) + " + …")

    def _handle_flags(event):
        """Обрабатывает нажатия модификаторов внутри диалога."""
        key_code = int(event.keyCode())
        modifier_name = MODIFIER_KEYCODES_MAP.get(key_code)
        if modifier_name is None:
            return event

        modifier_flags = int(event.modifierFlags())
        mask = MODIFIER_FLAG_MASKS.get(modifier_name, 0)
        if modifier_flags & mask:
            pressed_modifiers.add(modifier_name)
        else:
            pressed_modifiers.discard(modifier_name)

        if not captured_parts:
            _update_display()
        return event

    def _handle_key_down(event):
        """Фиксирует обычную клавишу при зажатых модификаторах."""
        if not pressed_modifiers:
            return event

        key_name = _event_key_name_static(event)
        if not key_name:
            return event

        all_modifier_names = {"alt", "alt_l", "alt_r", "shift", "shift_l", "shift_r", "ctrl", "ctrl_l", "ctrl_r", "cmd", "cmd_l", "cmd_r"}
        if key_name in all_modifier_names:
            return event

        sorted_mods = sorted(pressed_modifiers, key=lambda m: MODIFIER_DISPLAY_ORDER.index(m) if m in MODIFIER_DISPLAY_ORDER else 99)
        captured_parts.clear()
        captured_parts.extend(sorted_mods)
        captured_parts.append(key_name)
        _update_display()
        return None

    flags_mask = appkit.NSEventMaskFlagsChanged
    key_down_mask = appkit.NSEventMaskKeyDown

    local_flags_monitor = appkit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(flags_mask, _handle_flags)
    local_key_monitor = appkit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(key_down_mask, _handle_key_down)
    global_flags_monitor = appkit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(flags_mask, _handle_flags)
    global_key_monitor = appkit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(key_down_mask, _handle_key_down)

    try:
        response = alert.runModal()
    finally:
        appkit.NSEvent.removeMonitor_(local_flags_monitor)
        appkit.NSEvent.removeMonitor_(local_key_monitor)
        appkit.NSEvent.removeMonitor_(global_flags_monitor)
        appkit.NSEvent.removeMonitor_(global_key_monitor)

    _nsalert_first_button = 1000
    if response != _nsalert_first_button:
        return None

    if captured_parts:
        confirmed_combination[0] = "+".join(captured_parts)
    elif pressed_modifiers and len(pressed_modifiers) >= MIN_HOTKEY_PARTS:
        sorted_mods = sorted(pressed_modifiers, key=lambda m: MODIFIER_DISPLAY_ORDER.index(m) if m in MODIFIER_DISPLAY_ORDER else 99)
        confirmed_combination[0] = "+".join(sorted_mods)

    return confirmed_combination[0]


class GlobalKeyListener:
    """Обрабатывает глобальную комбинацию клавиш для запуска диктовки.

    Attributes:
        app: Экземпляр StatusBarApp, которым управляет listener.
        keys: Кортеж клавиш, которые образуют хоткей.
        pressed_keys: Набор клавиш, зажатых в текущий момент.
        triggered: Флаг, защищающий от повторного срабатывания при удержании.
    """

    def __init__(self, app, key_combination):
        """Создает listener для заданной комбинации клавиш.

        Args:
            app: Экземпляр приложения, у которого будет вызван toggle.
            key_combination: Строка с комбинацией клавиш.
        """
        self.app = app
        self.key_combination = normalize_key_combination(key_combination)
        self.key_names = self.key_combination.split("+")
        self.modifier_names = {"alt", "alt_l", "alt_r", "shift", "shift_l", "shift_r", "ctrl", "ctrl_l", "ctrl_r", "cmd", "cmd_l", "cmd_r"}
        self.required_modifiers = [name for name in self.key_names if name in self.modifier_names]
        self.required_key = next((name for name in self.key_names if name not in self.modifier_names), None)
        self.pressed_modifier_names = set()
        self.triggered = False
        self.flags_monitor = None
        self.key_down_monitor = None
        self._event_tap = None
        self._tap_source = None
        self._tap_run_loop = None
        self.appkit = cast("Any", AppKit)

    def stop(self):
        """Удаляет глобальные мониторы событий клавиатуры и CGEventTap."""
        if self.flags_monitor is not None:
            self.appkit.NSEvent.removeMonitor_(self.flags_monitor)
            self.flags_monitor = None
        if self.key_down_monitor is not None:
            self.appkit.NSEvent.removeMonitor_(self.key_down_monitor)
            self.key_down_monitor = None
        if self._event_tap is not None:
            Quartz.CGEventTapEnable(self._event_tap, False)
            if self._tap_source is not None and self._tap_run_loop is not None:
                Quartz.CFRunLoopRemoveSource(
                    self._tap_run_loop,
                    self._tap_source,
                    Quartz.kCFRunLoopCommonModes,
                )
            self._event_tap = None
            self._tap_source = None
            self._tap_run_loop = None

    def update_key_combination(self, key_combination):
        """Обновляет комбинацию клавиш без пересоздания listener."""
        self.key_combination = normalize_key_combination(key_combination)
        self.key_names = self.key_combination.split("+")
        self.required_modifiers = [name for name in self.key_names if name in self.modifier_names]
        self.required_key = next((name for name in self.key_names if name not in self.modifier_names), None)
        self.pressed_modifier_names.clear()
        self.triggered = False

    def start(self):
        """Запускает глобальный монитор событий клавиатуры через AppKit.

        Для keyDown-событий пытается создать CGEventTap, который позволяет
        подавлять символ хоткея (не пропускать его в активное приложение).
        Если CGEventTap недоступен (нет разрешения Accessibility), используется
        обычный NSEvent-монитор (наблюдение без подавления).
        """
        flags_mask = self.appkit.NSEventMaskFlagsChanged
        self.flags_monitor = self.appkit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
            flags_mask,
            self._handle_flags_changed,
        )

        # Пытаемся создать CGEventTap для подавления символа хоткея
        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionDefault,
            Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown),
            self._cgevent_tap_callback,
            None,
        )

        if tap is not None:
            self._event_tap = tap
            self._tap_source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
            self._tap_run_loop = Quartz.CFRunLoopGetCurrent()
            Quartz.CFRunLoopAddSource(
                self._tap_run_loop,
                self._tap_source,
                Quartz.kCFRunLoopCommonModes,
            )
            Quartz.CGEventTapEnable(tap, True)
            LOGGER.info("⌨️ CGEventTap создан — символ хоткея будет подавлен")
        else:
            # Нет разрешения Accessibility — фоллбэк на NSEvent монитор
            LOGGER.warning(
                "⌨️ Не удалось создать CGEventTap (нет разрешения Accessibility?). "
                "Символ хоткея может просочиться в активное приложение."
            )
            key_down_mask = self.appkit.NSEventMaskKeyDown
            self.key_down_monitor = self.appkit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                key_down_mask,
                self._handle_key_down_nsevent,
            )

    def _required_modifiers_are_pressed(self):
        """Проверяет, зажаты ли нужные modifier-клавиши."""
        return all(
            any(hotkey_name_matches(expected_name, pressed_name) for pressed_name in self.pressed_modifier_names)
            for expected_name in self.required_modifiers
        )

    def _event_is_modifier_pressed(self, event, modifier_name):
        """Определяет, находится ли modifier в нажатом состоянии для flagsChanged-события.

        Args:
            event: Системное NSEvent.
            modifier_name: Имя modifier-клавиши.

        Returns:
            True, если соответствующий modifier сейчас зажат.
        """
        modifier_flags = int(event.modifierFlags())
        mask = MODIFIER_FLAG_MASKS.get(modifier_name, 0)
        return bool(modifier_flags & mask)

    def _handle_flags_changed(self, event):
        """Обрабатывает глобальные изменения modifier-клавиш.

        Args:
            event: Системное NSEvent.
        """
        key_code = int(event.keyCode())
        modifier_name = MODIFIER_KEYCODES_MAP.get(key_code)
        if modifier_name is None:
            return

        if self._event_is_modifier_pressed(event, modifier_name):
            self.pressed_modifier_names.add(modifier_name)
        else:
            self.pressed_modifier_names.discard(modifier_name)
            self.triggered = False

        if self.required_key is None and self._required_modifiers_are_pressed() and not self.triggered:
            LOGGER.info("⌨️ Сработал глобальный хоткей: %s", self.key_combination)
            self.triggered = True
            self.app.toggle()

    def _event_key_name(self, event):
        """Преобразует NSEvent в строковое имя клавиши."""
        return _event_key_name_static(event)

    def _check_key_down(self, event):
        """Проверяет, соответствует ли keyDown-событие хоткею.

        Args:
            event: Системное NSEvent.

        Returns:
            True, если хоткей сработал и событие нужно подавить.
        """
        if self.required_key is None:
            if not self._required_modifiers_are_pressed():
                self.triggered = False
            return False

        event_key_name = self._event_key_name(event)
        if self._required_modifiers_are_pressed() and hotkey_name_matches(self.required_key, event_key_name) and not self.triggered:
            LOGGER.info("⌨️ Сработал глобальный хоткей: %s", self.key_combination)
            self.triggered = True
            self.app.toggle()
            return True
        if event_key_name != self.required_key:
            self.triggered = False
        return False

    def _handle_key_down_nsevent(self, event):
        """Обработчик keyDown для NSEvent-монитора (фоллбэк без подавления).

        Args:
            event: Системное NSEvent.
        """
        self._check_key_down(event)

    def _cgevent_tap_callback(self, _proxy, event_type, cg_event, _refcon):
        """Callback для CGEventTap — подавляет keyDown если это хоткей.

        Args:
            _proxy: CGEventTapProxy (не используется).
            event_type: Тип CG-события.
            cg_event: Объект CGEvent.
            _refcon: Пользовательские данные (не используются).

        Returns:
            None если событие нужно подавить, иначе cg_event.
        """
        # Если tap был автоматически отключён из-за таймаута, включаем обратно
        if event_type == Quartz.kCGEventTapDisabledByTimeout:
            LOGGER.warning("⌨️ CGEventTap отключён по таймауту, включаем обратно")
            if self._event_tap is not None:
                Quartz.CGEventTapEnable(self._event_tap, True)
            return cg_event

        if event_type == Quartz.kCGEventTapDisabledByUserInput:
            return cg_event

        ns_event = self._ns_event_from_cgevent(cg_event)
        if ns_event is None:
            return cg_event

        if self._check_key_down(ns_event):
            # Подавляем событие — символ хоткея не попадёт в активное приложение
            return None
        return cg_event

    def _ns_event_from_cgevent(self, cg_event):
        """Конвертирует CGEvent в NSEvent.

        Args:
            cg_event: Объект CGEvent.

        Returns:
            NSEvent или None при ошибке конвертации.
        """
        try:
            return self.appkit.NSEvent.eventWithCGEvent_(cg_event)
        except Exception:
            return None


class MultiHotkeyListener:
    """Управляет несколькими глобальными хоткеями одновременно."""

    def __init__(self, app, key_combinations):
        """Создает набор listener-ов для списка комбинаций клавиш."""
        self.app = app
        self.key_combinations = []
        self.listeners = []
        self._build_listeners(key_combinations)

    def start(self):
        """Запускает все глобальные listener-ы."""
        for listener in self.listeners:
            listener.start()

    def stop(self):
        """Останавливает все глобальные listener-ы."""
        for listener in self.listeners:
            listener.stop()

    def _build_listeners(self, key_combinations):
        """Нормализует комбинации и создаёт listener-ы без запуска."""
        normalized = []
        for key_combination in key_combinations:
            if not key_combination:
                continue
            normalized.append(normalize_key_combination(key_combination))

        if not normalized:
            raise ValueError("Нужно указать хотя бы один хоткей.")

        self.key_combinations = normalized
        self.listeners = [GlobalKeyListener(self.app, key_combination) for key_combination in self.key_combinations]

    def update_key_combinations(self, key_combinations):
        """Пересоздает listener-ы для нового списка комбинаций и запускает их."""
        self.stop()
        self._build_listeners(key_combinations)
        self.start()


class DoubleCommandKeyListener:
    """Обрабатывает режим управления через правую клавишу Command.

    Attributes:
        app: Экземпляр приложения, у которого будет вызван toggle.
        key: Клавиша, используемая для переключения записи.
        last_press_time: Время предыдущего нажатия для определения двойного клика.
    """

    def __init__(self, app):
        """Создает listener для режима двойного нажатия Command.

        Args:
            app: Экземпляр приложения, у которого будет вызван toggle.
        """
        self.app = app
        self.key = keyboard.Key.cmd_r
        self.last_press_time = 0.0

    def on_key_press(self, key):
        """Обрабатывает нажатие правой клавиши Command.

        Args:
            key: Объект клавиши из pynput.
        """
        is_listening = self.app.started
        if key == self.key:
            current_time = time.time()
            if is_listening or current_time - self.last_press_time < DOUBLE_COMMAND_PRESS_INTERVAL:
                self.app.toggle()
            self.last_press_time = current_time

    def on_key_release(self, key):
        """Игнорирует отпускание клавиши в этом режиме.

        Args:
            key: Объект клавиши из pynput.
        """
        del key


class RecordingOverlay:
    """Всплывающий индикатор записи рядом с курсором ввода.

    Показывает полупрозрачное окошко с красной точкой и таймером записи.
    Окошко появляется рядом с текстовым курсором (кареткой) при старте записи
    и остаётся на месте до завершения или отмены записи.
    Если получить позицию каретки невозможно, используется позиция мыши.

    Attributes:
        _window: NSWindow окошко или None, если не показано.
        _label: NSTextField для отображения текста таймера.
    """

    _WINDOW_WIDTH = 110
    _WINDOW_HEIGHT = 30
    _FONT_SIZE = 14
    _CORNER_RADIUS = 8
    _CARET_OFFSET_X = 4
    _CARET_OFFSET_Y = 4
    _MOUSE_OFFSET_X = 20
    _MOUSE_OFFSET_Y = 10
    _LABEL_HEIGHT = 20

    def __init__(self):
        """Инициализирует overlay без создания окна."""
        self._window = None
        self._label = None

    @staticmethod
    def _get_caret_position():
        """Определяет экранную позицию курсора ввода через Accessibility API.

        Запрашивает у сфокусированного UI-элемента диапазон выделения
        (kAXSelectedTextRangeAttribute), затем получает его экранные
        координаты через kAXBoundsForRangeParameterizedAttribute.

        Returns:
            Кортеж (x, y, height) в координатах Quartz (origin сверху-слева)
            или None, если курсор ввода определить не удалось.
        """
        try:
            import HIServices  # noqa: PLC0415

            system_wide = HIServices.AXUIElementCreateSystemWide()
            err, focused = HIServices.AXUIElementCopyAttributeValue(
                system_wide, HIServices.kAXFocusedUIElementAttribute, None,
            )
            if err != 0 or focused is None:
                return None

            err, text_range = HIServices.AXUIElementCopyAttributeValue(
                focused, "AXSelectedTextRange", None,
            )
            if err != 0 or text_range is None:
                return None

            err, bounds_value = HIServices.AXUIElementCopyParameterizedAttributeValue(
                focused, "AXBoundsForRange", text_range, None,
            )
            if err != 0 or bounds_value is None:
                return None

            # bounds_value — AXValue типа CGRect
            if hasattr(bounds_value, "x"):
                # Прямой CGRect/NSRect
                return (bounds_value.origin.x, bounds_value.origin.y, bounds_value.size.height)

            # AXValueGetValue распаковывает AXValue в CGRect
            import ctypes as _ct  # noqa: PLC0415

            class _CGRect(_ct.Structure):
                class _CGPoint(_ct.Structure):
                    _fields_ = [("x", _ct.c_double), ("y", _ct.c_double)]

                class _CGSize(_ct.Structure):
                    _fields_ = [("width", _ct.c_double), ("height", _ct.c_double)]

                _fields_ = [("origin", _CGPoint), ("size", _CGSize)]

            rect = _CGRect()
            # kAXValueTypeCGRect = 4
            ok = HIServices.AXValueGetValue(bounds_value, 4, _ct.byref(rect))
            if not ok:
                return None
            return (rect.origin.x, rect.origin.y, rect.size.height)  # noqa: TRY300
        except Exception:
            LOGGER.debug("🎯 Не удалось определить позицию каретки через AX API", exc_info=True)
            return None

    def show(self):
        """Показывает индикатор записи рядом с курсором ввода (или мыши)."""
        try:
            self.hide()

            screen = AppKit.NSScreen.mainScreen()
            if screen is None:
                LOGGER.warning("🎯 Нет доступного экрана для показа индикатора")
                return

            screen_frame = screen.frame()
            screen_height = screen_frame.size.height

            # Пробуем получить позицию каретки (координаты Quartz: origin сверху-слева)
            caret = self._get_caret_position()
            if caret is not None:
                qx, qy, caret_h = caret
                # Конвертируем Quartz → Cocoa (origin снизу-слева)
                cocoa_y = screen_height - qy - caret_h
                pos_x = qx + self._CARET_OFFSET_X
                pos_y = cocoa_y - self._WINDOW_HEIGHT - self._CARET_OFFSET_Y
                LOGGER.info("🎯 Позиция каретки: Quartz(%.0f, %.0f), Cocoa(%.0f, %.0f)", qx, qy, pos_x, pos_y)
            else:
                # Фоллбэк: позиция мыши (уже в координатах Cocoa)
                mouse_loc = AppKit.NSEvent.mouseLocation()
                pos_x = mouse_loc.x + self._MOUSE_OFFSET_X
                pos_y = mouse_loc.y + self._MOUSE_OFFSET_Y
                LOGGER.info("🎯 Каретка не найдена, используем позицию мыши: (%.0f, %.0f)", pos_x, pos_y)

            # Следим, чтобы окошко не выходило за границы экрана
            if pos_x + self._WINDOW_WIDTH > screen_frame.origin.x + screen_frame.size.width:
                pos_x = pos_x - self._WINDOW_WIDTH - self._CARET_OFFSET_X * 2
            pos_y = max(pos_y, screen_frame.origin.y)
            if pos_y + self._WINDOW_HEIGHT > screen_frame.origin.y + screen_frame.size.height:
                pos_y = screen_frame.origin.y + screen_frame.size.height - self._WINDOW_HEIGHT

            frame = ((pos_x, pos_y), (self._WINDOW_WIDTH, self._WINDOW_HEIGHT))

            # NSWindowStyleMaskBorderless = 0 — окно без рамки и заголовка
            window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                frame,
                0,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            window.setLevel_(AppKit.NSFloatingWindowLevel)
            window.setOpaque_(False)
            window.setIgnoresMouseEvents_(True)
            window.setHasShadow_(True)
            window.setMovableByWindowBackground_(False)
            window.setReleasedWhenClosed_(False)
            window.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorStationary
            )

            # Прозрачный фон окна, визуал рисуем через content view
            window.setBackgroundColor_(AppKit.NSColor.clearColor())

            content_view = window.contentView()
            content_view.setWantsLayer_(True)
            layer = content_view.layer()
            layer.setCornerRadius_(self._CORNER_RADIUS)
            layer.setMasksToBounds_(True)
            layer.setBackgroundColor_(
                Quartz.CGColorCreateGenericRGB(0.15, 0.15, 0.15, 0.88)
            )

            label = AppKit.NSTextField.labelWithString_("🔴 00:00")
            label_y = (self._WINDOW_HEIGHT - self._LABEL_HEIGHT) / 2.0
            label.setFrame_(((0, label_y), (self._WINDOW_WIDTH, self._LABEL_HEIGHT)))
            label.setAlignment_(AppKit.NSTextAlignmentCenter)
            label.setTextColor_(AppKit.NSColor.whiteColor())
            label.setFont_(AppKit.NSFont.monospacedSystemFontOfSize_weight_(self._FONT_SIZE, 0.0))
            label.setDrawsBackground_(False)
            label.setBezeled_(False)
            content_view.addSubview_(label)

            window.orderFrontRegardless()

            self._window = window
            self._label = label
            LOGGER.info("🎯 Индикатор записи показан: (%.0f, %.0f)", pos_x, pos_y)
        except Exception:
            LOGGER.exception("❌ Не удалось показать индикатор записи")

    def update_time(self, elapsed_seconds):
        """Обновляет отображение таймера.

        Args:
            elapsed_seconds: Количество прошедших секунд записи.
        """
        if self._label is None:
            return
        minutes, seconds = divmod(int(elapsed_seconds), 60)
        self._label.setStringValue_(f"🔴 {minutes:02d}:{seconds:02d}")

    def hide(self):
        """Скрывает и уничтожает окошко индикатора."""
        if self._window is not None:
            self._window.orderOut_(None)
            self._window.close()
            self._window = None
            self._label = None
            LOGGER.info("🎯 Индикатор записи скрыт")

    @property
    def is_visible(self):
        """Возвращает True, если индикатор сейчас показан."""
        return self._window is not None


class StatusBarApp(rumps.App):
    """Menu bar приложение для управления записью и распознаванием.

    Attributes:
        languages: Доступные языки распознавания или None.
        current_language: Текущий выбранный язык или None.
        started: Флаг активной записи.
        recorder: Объект записи аудио.
        max_time: Максимальная длительность записи в секундах.
        elapsed_time: Количество секунд с начала текущей записи.
        status_timer: Таймер обновления индикатора в строке меню.
    """

    def __init__(
        self,
        recorder,
        model_name,
        hotkey_status,
        languages=None,
        max_time=None,
        key_combination=None,
        secondary_hotkey_status=None,
        secondary_key_combination=None,
    ):
        """Создает menu bar приложение.

        Args:
            recorder: Объект Recorder для записи и распознавания.
            model_name: Имя модели, показываемое в меню приложения.
            hotkey_status: Строка для отображения текущего хоткея в меню.
            languages: Необязательный список доступных языков.
            max_time: Необязательный лимит длительности записи в секундах.
            key_combination: Нормализованная строка комбинации клавиш.
            secondary_hotkey_status: Строка для отображения дополнительного хоткея.
            secondary_key_combination: Нормализованная строка дополнительной комбинации.
        """
        super().__init__("whisper", "⏯")
        self.recorder = recorder
        self.model_repo = model_name
        self.model_name = model_name.rsplit("/", maxsplit=1)[-1]
        self.hotkey_status = hotkey_status
        self.secondary_hotkey_status = secondary_hotkey_status or "не задан"
        self._primary_key_combination = key_combination or ""
        self._secondary_key_combination = secondary_key_combination or ""
        self.max_time_options = list(MAX_TIME_PRESETS)
        if max_time not in self.max_time_options:
            self.max_time_options.insert(0, max_time)
        self.model_options = list(MODEL_PRESETS)
        if self.model_repo not in self.model_options:
            self.model_options.insert(0, self.model_repo)
        self.languages = languages
        self.input_devices = list_input_devices()
        self.current_language = languages[0] if languages is not None else None

        # Загружаем сохранённый микрофон по имени из NSUserDefaults
        saved_device_name = _load_defaults_str(DEFAULTS_KEY_INPUT_DEVICE)
        saved_device = (
            next((d for d in self.input_devices if d["name"] == saved_device_name), None)
            if saved_device_name is not None
            else None
        )
        if saved_device is not None:
            self.current_input_device = saved_device
        else:
            self.current_input_device = next(
                (device for device in self.input_devices if device["is_default"]), None
            )
            if saved_device_name is not None:
                LOGGER.warning(
                    "🎙️ Сохранённый микрофон '%s' не найден, используется системный по умолчанию",
                    saved_device_name,
                )
        if self.current_input_device is None and self.input_devices:
            self.current_input_device = self.input_devices[0]
        self.state = STATUS_IDLE
        self.permission_status = {
            "accessibility": get_accessibility_status(),
            "input_monitoring": get_input_monitoring_status(),
            "microphone": None,
        }
        self.status_item = rumps.MenuItem(f"🔄 Статус: {self._state_label()}")
        self.model_item = rumps.MenuItem(f"🧠 Модель: {self.model_name}")
        self.hotkey_item = rumps.MenuItem(f"⌨️ Основной хоткей: {self.hotkey_status}")
        self.secondary_hotkey_item = rumps.MenuItem(f"⌨️ Доп. хоткей: {self.secondary_hotkey_status}")
        self.change_hotkey_item = rumps.MenuItem("⌨️ Изменить основной хоткей…", callback=self.change_hotkey)
        self.change_secondary_hotkey_item = rumps.MenuItem("⌨️ Изменить доп. хоткей…", callback=self.change_secondary_hotkey)
        self.show_recording_notification = _load_defaults_bool(DEFAULTS_KEY_RECORDING_NOTIFICATION, True)
        self.recording_notification_item = rumps.MenuItem(
            "🔔 Уведомление о старте записи",
            callback=self.toggle_recording_notification,
        )
        self.recording_notification_item.state = int(self.show_recording_notification)

        self.show_recording_overlay = _load_defaults_bool(DEFAULTS_KEY_RECORDING_OVERLAY, True)
        self.recording_overlay_item = rumps.MenuItem(
            "🎯 Индикатор записи у курсора",
            callback=self.toggle_recording_overlay,
        )
        self.recording_overlay_item.state = int(self.show_recording_overlay)
        self.recording_overlay = RecordingOverlay()

        # Подменю «Метод ввода»
        self.paste_method_menu = rumps.MenuItem("📝 Метод ввода")
        transcriber = self.recorder.transcriber if hasattr(self.recorder, "transcriber") else None
        self.paste_cgevent_item = rumps.MenuItem("Прямой ввод (CGEvent)", callback=self.toggle_paste_cgevent)
        self.paste_ax_item = rumps.MenuItem("Accessibility API", callback=self.toggle_paste_ax)
        self.paste_clipboard_item = rumps.MenuItem("Буфер обмена (Cmd+V)", callback=self.toggle_paste_clipboard)
        if transcriber is not None:
            self.paste_cgevent_item.state = int(transcriber.paste_cgevent_enabled)
            self.paste_ax_item.state = int(transcriber.paste_ax_enabled)
            self.paste_clipboard_item.state = int(transcriber.paste_clipboard_enabled)
        else:
            self.paste_cgevent_item.state = 1
        self.paste_method_menu.add(self.paste_cgevent_item)
        self.paste_method_menu.add(self.paste_ax_item)
        self.paste_method_menu.add(self.paste_clipboard_item)

        # Подменю «История текста»
        self.history_menu = rumps.MenuItem("📋 История текста")
        self._history_title_to_text = {}
        self._refresh_history_menu()
        if transcriber is not None:
            transcriber.history_callback = self._refresh_history_menu

        self.language_item = rumps.MenuItem(f"🌍 Язык: {self._format_language()}")
        self.input_device_item = rumps.MenuItem(f"🎙️ Микрофон: {self._format_input_device()}")
        self.max_time_item = rumps.MenuItem(f"⏱ Длительность записи: {format_max_time_status(max_time)}")
        self.accessibility_item = rumps.MenuItem(self._permission_title("Accessibility", self.permission_status["accessibility"]))
        self.input_monitoring_item = rumps.MenuItem(self._permission_title("Input Monitoring", self.permission_status["input_monitoring"]))
        self.microphone_item = rumps.MenuItem(self._permission_title("Microphone", self.permission_status["microphone"]))
        self.request_accessibility_item = rumps.MenuItem("🛂 Запросить Accessibility", callback=self.request_accessibility_access)
        self.request_input_monitoring_item = rumps.MenuItem("🛂 Запросить Input Monitoring", callback=self.request_input_monitoring_access)

        menu = [
            "Начать запись",
            "Остановить запись",
            self.status_item,
            self.model_item,
            self.hotkey_item,
            self.secondary_hotkey_item,
            self.change_hotkey_item,
            self.change_secondary_hotkey_item,
            self.recording_notification_item,
            self.recording_overlay_item,
            self.paste_method_menu,
            self.history_menu,
            self.language_item,
            self.input_device_item,
            self.max_time_item,
            "🧠 Выбрать модель",
            "🎙️ Выбрать микрофон",
            "⏱ Выбрать лимит записи",
            self.accessibility_item,
            self.input_monitoring_item,
            self.microphone_item,
            self.request_accessibility_item,
            self.request_input_monitoring_item,
            None,
        ]

        if languages is not None and len(languages) > 1:
            for lang in languages:
                callback = self.change_language
                menu.append(rumps.MenuItem(lang, callback=callback))
            menu.append(None)

        if self.input_devices:
            for device in self.input_devices:
                title = microphone_menu_title(device)
                callback = self.change_input_device
                menu.append(rumps.MenuItem(title, callback=callback))
            menu.append(None)

        menu.extend(rumps.MenuItem(self._model_menu_title(model), callback=self.change_model) for model in self.model_options)
        menu.append(None)

        menu.extend(
            rumps.MenuItem(self._max_time_menu_title(max_time_value), callback=self.change_max_time)
            for max_time_value in self.max_time_options
        )
        menu.append(None)

        self.menu = menu
        self._menu_item("Остановить запись").set_callback(None)

        self.started = False
        self.key_listener = cast("Any", None)
        self.recorder.set_input_device(self.current_input_device)
        self.recorder.set_status_callback(self.set_state)
        self.recorder.set_permission_callback(self.set_permission_status)
        self.max_time = max_time
        self.elapsed_time = 0
        self.status_timer = rumps.Timer(self.on_status_tick, 1)
        self.status_timer.start()
        self._refresh_selection_states()

        # Глобальный монитор Escape для отмены записи
        appkit = cast("Any", AppKit)
        self._escape_monitor = appkit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
            appkit.NSEventMaskKeyDown,
            self._handle_escape_key,
        )

    def _menu_item(self, title):
        """Возвращает пункт меню по заголовку.

        Args:
            title: Текст пункта меню.

        Returns:
            Объект пункта меню из rumps.
        """
        return cast("Any", self.menu)[title]

    def _state_label(self):
        """Возвращает человекочитаемое имя текущего состояния."""
        labels = {
            STATUS_IDLE: "ожидание",
            STATUS_RECORDING: "запись",
            STATUS_TRANSCRIBING: "распознавание",
        }
        return labels.get(self.state, "неизвестно")

    def _format_input_device(self):
        """Возвращает строку текущего микрофона для меню."""
        if self.current_input_device is None:
            return "системный по умолчанию"
        return microphone_menu_title(self.current_input_device)

    def _format_language(self):
        """Возвращает строку текущего языка для меню."""
        if self.current_language is None:
            return "автоопределение"
        return self.current_language

    def _model_menu_title(self, model_repo):
        """Возвращает подпись пункта меню модели."""
        return f"Модель: {model_repo.rsplit('/', maxsplit=1)[-1]}"

    def _max_time_menu_title(self, max_time_value):
        """Возвращает подпись пункта меню лимита записи."""
        return f"Лимит: {format_max_time_status(max_time_value)}"

    def _permission_title(self, permission_name, permission_status):
        """Формирует строку статуса разрешения для меню.

        Args:
            permission_name: Имя разрешения.
            permission_status: Булев статус разрешения или None.

        Returns:
            Строка для пункта меню.
        """
        return f"{permission_name}: {permission_label(permission_status)}"

    def _refresh_permission_items(self):
        """Обновляет пункты меню со статусами разрешений."""
        self.permission_status["accessibility"] = get_accessibility_status()
        self.permission_status["input_monitoring"] = get_input_monitoring_status()
        self.accessibility_item.title = self._permission_title("Accessibility", self.permission_status["accessibility"])
        self.input_monitoring_item.title = self._permission_title("Input Monitoring", self.permission_status["input_monitoring"])
        self.microphone_item.title = self._permission_title("Microphone", self.permission_status["microphone"])

    def _refresh_selection_states(self):
        """Обновляет отметки выбранных пунктов в списках меню."""
        for model in self.model_options:
            self._menu_item(self._model_menu_title(model)).state = int(model == self.model_repo)

        for max_time_value in self.max_time_options:
            self._menu_item(self._max_time_menu_title(max_time_value)).state = int(max_time_value == self.max_time)

        if self.input_devices:
            for device in self.input_devices:
                title = microphone_menu_title(device)
                self._menu_item(title).state = int(device == self.current_input_device)

        if self.languages is not None and len(self.languages) > 1:
            for lang in self.languages:
                self._menu_item(lang).state = int(lang == self.current_language)

    def _refresh_title_and_status(self):
        """Обновляет иконку и строку статуса в меню."""
        self.status_item.title = f"🔄 Статус: {self._state_label()}"
        self._refresh_permission_items()

        if self.state == STATUS_TRANSCRIBING:
            self.title = "🧠"
            return

        if self.state == STATUS_IDLE:
            self.title = "⏯"

    def _active_key_combinations(self):
        """Возвращает список всех включенных комбинаций клавиш."""
        return [key_combination for key_combination in (self._primary_key_combination, self._secondary_key_combination) if key_combination]

    def _refresh_hotkey_items(self):
        """Обновляет подписи пунктов меню с основным и дополнительным хоткеями."""
        if self._primary_key_combination:
            self.hotkey_status = format_hotkey_status(self._primary_key_combination)
        if self._secondary_key_combination:
            self.secondary_hotkey_status = format_hotkey_status(self._secondary_key_combination)
        else:
            self.secondary_hotkey_status = "не задан"

        self.hotkey_item.title = f"⌨️ Основной хоткей: {self.hotkey_status}"
        self.secondary_hotkey_item.title = f"⌨️ Доп. хоткей: {self.secondary_hotkey_status}"

    def _can_update_hotkeys_runtime(self):
        """Проверяет, поддерживает ли текущий listener горячее обновление хоткеев."""
        return hasattr(self.key_listener, "update_key_combinations")

    def _apply_hotkey_changes(self):
        """Применяет обновленные комбинации к меню и активному listener-у."""
        self._refresh_hotkey_items()
        if self._can_update_hotkeys_runtime():
            listener = cast("Any", self.key_listener)
            listener.update_key_combinations(self._active_key_combinations())
            return True
        return False

    def _update_hotkey_value(self, *, is_secondary, new_combination):
        """Обновляет основную или дополнительную комбинацию с проверкой на дубликаты."""
        if is_secondary:
            if new_combination and new_combination == self._primary_key_combination:
                raise ValueError("Дополнительный хоткей должен отличаться от основного.")
            self._secondary_key_combination = new_combination
            return

        if new_combination == self._secondary_key_combination:
            raise ValueError("Основной хоткей должен отличаться от дополнительного.")
        self._primary_key_combination = new_combination

    def set_state(self, state):
        """Сохраняет новое состояние приложения.

        Args:
            state: Новый идентификатор состояния.
        """
        self.state = state

    def set_permission_status(self, permission_name, status):
        """Сохраняет новый статус разрешения.

        Args:
            permission_name: Имя разрешения.
            status: Булев статус разрешения.
        """
        self.permission_status[permission_name] = status

    def change_input_device(self, sender):
        """Переключает текущее устройство ввода."""
        selected_device = next(
            (device for device in self.input_devices if microphone_menu_title(device) == sender.title),
            None,
        )
        if selected_device is None:
            return

        if selected_device == self.current_input_device:
            return

        self.current_input_device = selected_device
        self.recorder.set_input_device(selected_device)
        self.input_device_item.title = f"🎙️ Микрофон: {self._format_input_device()}"
        _save_defaults_str(DEFAULTS_KEY_INPUT_DEVICE, selected_device["name"])
        LOGGER.info(
            "🎙️ Выбран микрофон: index=%s, name=%s",
            selected_device["index"],
            selected_device["name"],
        )
        self._refresh_selection_states()

    def change_language(self, sender):
        """Переключает текущий язык распознавания.

        Args:
            sender: Пункт меню, выбранный пользователем.
        """
        if self.languages is None:
            return

        if sender.title == self.current_language:
            return

        self.current_language = sender.title
        self.language_item.title = f"🌍 Язык: {self._format_language()}"
        _save_defaults_str(DEFAULTS_KEY_LANGUAGE, sender.title)
        self._refresh_selection_states()

    def change_model(self, sender):
        """Переключает модель распознавания из списка доступных."""
        selected_model = next((model for model in self.model_options if self._model_menu_title(model) == sender.title), None)
        if selected_model is None or selected_model == self.model_repo:
            return

        self.model_repo = selected_model
        self.model_name = selected_model.rsplit("/", maxsplit=1)[-1]
        self.recorder.transcriber.model_name = selected_model
        self.model_item.title = f"🧠 Модель: {self.model_name}"
        _save_defaults_str(DEFAULTS_KEY_MODEL, selected_model)
        self._refresh_selection_states()
        LOGGER.info("🧠 Выбрана модель: %s", selected_model)
        notify_user("MLX Whisper Dictation", f"Модель переключена: {self.model_name}")

    def change_max_time(self, sender):
        """Переключает лимит длительности записи из списка."""
        title_to_value = {self._max_time_menu_title(value): value for value in self.max_time_options}
        if sender.title not in title_to_value:
            return
        selected_max_time = title_to_value[sender.title]
        if selected_max_time == self.max_time:
            return

        self.max_time = selected_max_time
        self.max_time_item.title = f"⏱ Длительность записи: {format_max_time_status(self.max_time)}"
        _save_defaults_optional_float(DEFAULTS_KEY_MAX_TIME, selected_max_time)
        self._refresh_selection_states()
        LOGGER.info("⏱ Обновлен лимит записи: %s", format_max_time_status(self.max_time))

    def change_hotkey(self, _):
        """Открывает диалог для смены комбинации клавиш через захват нажатия."""
        if not self._can_update_hotkeys_runtime():
            notify_user("MLX Whisper Dictation", "Смена хоткея недоступна в режиме двойного нажатия Command.")
            return

        result = capture_hotkey_combination(
            "Изменить основной хоткей",
            "Нажмите нужную комбинацию клавиш.\nНапример: зажмите Ctrl+Shift+Alt и нажмите T.",
            current_combination=self._primary_key_combination,
        )
        if result is None:
            return

        try:
            normalized = normalize_key_combination(result)
            self._update_hotkey_value(is_secondary=False, new_combination=normalized)
        except ValueError as error:
            notify_user("MLX Whisper Dictation", f"Ошибка: {error}")
            return

        self._apply_hotkey_changes()
        _save_defaults_str(DEFAULTS_KEY_PRIMARY_HOTKEY, normalized)
        LOGGER.info("⌨️ Основной хоткей изменён на: %s", normalized)
        notify_user("MLX Whisper Dictation", f"Основной хоткей изменён: {self.hotkey_status}")

    def change_secondary_hotkey(self, _):
        """Открывает диалог для смены дополнительной комбинации клавиш через захват."""
        if not self._can_update_hotkeys_runtime():
            notify_user("MLX Whisper Dictation", "Смена хоткея недоступна в режиме двойного нажатия Command.")
            return

        result = capture_hotkey_combination(
            "Изменить доп. хоткей",
            "Нажмите нужную комбинацию клавиш.\nОставьте пустым и нажмите Применить, чтобы отключить.",
            current_combination=self._secondary_key_combination,
        )
        if result is None:
            return

        try:
            normalized = normalize_key_combination(result) if result else ""
            self._update_hotkey_value(is_secondary=True, new_combination=normalized)
        except ValueError as error:
            notify_user("MLX Whisper Dictation", f"Ошибка: {error}")
            return

        self._apply_hotkey_changes()
        _save_defaults_str(DEFAULTS_KEY_SECONDARY_HOTKEY, normalized)
        if normalized:
            LOGGER.info("⌨️ Дополнительный хоткей изменён на: %s", normalized)
            notify_user("MLX Whisper Dictation", f"Доп. хоткей изменён: {self.secondary_hotkey_status}")
            return

        LOGGER.info("⌨️ Дополнительный хоткей отключён")
        notify_user("MLX Whisper Dictation", "Доп. хоткей отключён.")

    def request_accessibility_access(self, _):
        """Повторно запрашивает у macOS доступ к Accessibility."""
        granted = request_accessibility_permission()
        self.permission_status["accessibility"] = get_accessibility_status()
        self._refresh_permission_items()
        if granted or self.permission_status["accessibility"] is True:
            notify_user("MLX Whisper Dictation", "Доступ к Accessibility подтвержден.")
            return

        warn_missing_accessibility_permission()

    def request_input_monitoring_access(self, _):
        """Повторно запрашивает у macOS доступ к Input Monitoring."""
        granted = request_input_monitoring_permission()
        self.permission_status["input_monitoring"] = get_input_monitoring_status()
        self._refresh_permission_items()
        if granted or self.permission_status["input_monitoring"] is True:
            notify_user("MLX Whisper Dictation", "Доступ к Input Monitoring подтвержден.")
            return

        warn_missing_input_monitoring_permission()

    def toggle_recording_notification(self, sender):
        """Переключает системное уведомление о старте записи."""
        self.show_recording_notification = not self.show_recording_notification
        sender.state = int(self.show_recording_notification)
        _save_defaults_bool(DEFAULTS_KEY_RECORDING_NOTIFICATION, self.show_recording_notification)
        LOGGER.info("🔔 Уведомление о старте записи: %s", "включено" if self.show_recording_notification else "выключено")

    def toggle_recording_overlay(self, sender):
        """Переключает всплывающий индикатор записи у курсора."""
        self.show_recording_overlay = not self.show_recording_overlay
        sender.state = int(self.show_recording_overlay)
        _save_defaults_bool(DEFAULTS_KEY_RECORDING_OVERLAY, self.show_recording_overlay)
        LOGGER.info("🎯 Индикатор записи у курсора: %s", "включён" if self.show_recording_overlay else "выключен")

    def toggle_paste_cgevent(self, sender):
        """Переключает метод вставки через CGEvent Unicode."""
        transcriber = self.recorder.transcriber
        transcriber.paste_cgevent_enabled = not transcriber.paste_cgevent_enabled
        sender.state = int(transcriber.paste_cgevent_enabled)
        _save_defaults_bool(DEFAULTS_KEY_PASTE_CGEVENT, transcriber.paste_cgevent_enabled)
        LOGGER.info("📝 Прямой ввод (CGEvent): %s", "включён" if transcriber.paste_cgevent_enabled else "выключен")

    def toggle_paste_ax(self, sender):
        """Переключает метод вставки через Accessibility API."""
        transcriber = self.recorder.transcriber
        transcriber.paste_ax_enabled = not transcriber.paste_ax_enabled
        sender.state = int(transcriber.paste_ax_enabled)
        _save_defaults_bool(DEFAULTS_KEY_PASTE_AX, transcriber.paste_ax_enabled)
        LOGGER.info("📝 Accessibility API: %s", "включён" if transcriber.paste_ax_enabled else "выключен")

    def toggle_paste_clipboard(self, sender):
        """Переключает метод вставки через буфер обмена (Cmd+V)."""
        transcriber = self.recorder.transcriber
        transcriber.paste_clipboard_enabled = not transcriber.paste_clipboard_enabled
        sender.state = int(transcriber.paste_clipboard_enabled)
        _save_defaults_bool(DEFAULTS_KEY_PASTE_CLIPBOARD, transcriber.paste_clipboard_enabled)
        LOGGER.info("📝 Буфер обмена (Cmd+V): %s", "включён" if transcriber.paste_clipboard_enabled else "выключен")

    def _format_history_title(self, text):
        """Форматирует текст для отображения в подменю истории.

        Заменяет переносы строк пробелами и обрезает до HISTORY_DISPLAY_LENGTH символов.

        Args:
            text: Полный текст записи.

        Returns:
            Сокращённая строка для пункта меню.
        """
        single_line = text.replace("\n", " ").replace("\r", " ")
        if len(single_line) > HISTORY_DISPLAY_LENGTH:
            return single_line[:HISTORY_DISPLAY_LENGTH] + "…"
        return single_line

    def _refresh_history_menu(self):
        """Обновляет подменю «История текста» из данных transcriber.

        Вызывается при каждом добавлении текста в историю.
        """
        if getattr(self.history_menu, "_menu", None) is not None:
            self.history_menu.clear()
        self._history_title_to_text = {}

        transcriber = self.recorder.transcriber if hasattr(self.recorder, "transcriber") else None
        history = transcriber.history if transcriber is not None else []

        if not history:
            empty_item = rumps.MenuItem("(пусто)")
            empty_item.set_callback(None)
            self.history_menu.add(empty_item)
            return

        for _idx, text in enumerate(history):
            title = self._format_history_title(text)
            # Гарантируем уникальность заголовков добавлением невидимого суффикса
            unique_title = title
            suffix_count = 0
            while unique_title in self._history_title_to_text:
                suffix_count += 1
                unique_title = f"{title} ({suffix_count})"
            self._history_title_to_text[unique_title] = text
            item = rumps.MenuItem(unique_title, callback=self._copy_history_item)
            self.history_menu.add(item)

    def _copy_history_item(self, sender):
        """Копирует выбранный элемент истории в буфер обмена.

        Args:
            sender: Пункт меню, по которому кликнули.
        """
        full_text = self._history_title_to_text.get(sender.title)
        if full_text is None:
            LOGGER.warning("⚠️ Не найден текст для пункта истории: %s", sender.title)
            return
        transcriber = self.recorder.transcriber
        transcriber._copy_text_to_clipboard(full_text)
        LOGGER.info("📋 Текст из истории скопирован в буфер обмена: %r", full_text[:80])
        notify_user(
            "MLX Whisper Dictation",
            "Текст скопирован в буфер обмена.",
        )

    @rumps.clicked("Начать запись")
    def start_app(self, _):
        """Запускает запись и обновляет состояние интерфейса.

        Args:
            _: Аргумент callback от rumps, который здесь не используется.
        """
        print("Слушаю...")
        LOGGER.info("🎙️ Запись началась")
        self.state = STATUS_RECORDING
        if self.show_recording_notification:
            notify_user(
                "MLX Whisper Dictation",
                "Запись началась. Говорите, пока в строке меню горит красный индикатор.",
            )
        self.started = True
        self._menu_item("Начать запись").set_callback(None)
        self._menu_item("Остановить запись").set_callback(self.stop_app)
        self.recorder.start(self.current_language)

        self.start_time = time.time()
        self.on_status_tick(None)

        if self.show_recording_overlay:
            self.recording_overlay.show()

    @rumps.clicked("Остановить запись")
    def stop_app(self, _):
        """Останавливает запись и запускает этап распознавания.

        Args:
            _: Аргумент callback от rumps, который здесь не используется.
        """
        if not self.started:
            return

        print("Распознаю...")
        LOGGER.info("⏹ Запись остановлена, запускаю распознавание")
        self.started = False
        self.state = STATUS_TRANSCRIBING
        self._refresh_title_and_status()
        self._menu_item("Остановить запись").set_callback(None)
        self._menu_item("Начать запись").set_callback(self.start_app)
        self.recorder.stop()
        self.recording_overlay.hide()
        print("Готово.\n")

    def on_status_tick(self, _):
        """Обновляет индикатор времени записи в строке меню.

        Args:
            _: Аргумент timer callback, который здесь не используется.
        """
        if not self.started:
            self._refresh_title_and_status()
            return

        self.elapsed_time = int(time.time() - self.start_time)
        minutes, seconds = divmod(self.elapsed_time, 60)
        self.title = f"{minutes:02d}:{seconds:02d} 🔴"
        self.status_item.title = f"🔄 Статус: {self._state_label()}"
        self.recording_overlay.update_time(self.elapsed_time)

        if self.max_time is not None and self.elapsed_time >= self.max_time:
            self.stop_app(None)

    def toggle(self):
        """Переключает приложение между состояниями записи и ожидания."""
        if self.started:
            self.stop_app(None)
        else:
            self.start_app(None)

    def _handle_escape_key(self, event):
        """Обрабатывает глобальное нажатие Escape для отмены записи.

        Args:
            event: Системное NSEvent (keyDown).
        """
        if int(event.keyCode()) == _KEYCODE_ESCAPE and self.started:
            self.cancel_recording()

    def cancel_recording(self):
        """Отменяет активную запись без распознавания.

        Останавливает запись, сбрасывает состояние в idle и обновляет меню.
        Записанное аудио отбрасывается.
        """
        if not self.started:
            return

        LOGGER.info("❌ Запись отменена пользователем (Escape)")
        self.started = False
        self.state = STATUS_IDLE
        self._refresh_title_and_status()
        self._menu_item("Остановить запись").set_callback(None)
        self._menu_item("Начать запись").set_callback(self.start_app)
        self.recorder.cancel()
        self.recording_overlay.hide()


def _resolve_persistent_settings(args):
    """Заполняет не указанные явно аргументы из NSUserDefaults или хардкодных дефолтов.

    Если аргумент был явно передан через CLI (не None), его значение сохраняется
    в NSUserDefaults для последующих запусков. Если аргумент не указан (None),
    используется сохранённое значение из NSUserDefaults или хардкодный дефолт.

    Args:
        args: Пространство имён argparse после parser.parse_args().
    """
    _str_settings = {
        "model": (DEFAULTS_KEY_MODEL, DEFAULT_MODEL_NAME),
        "key_combination": (
            DEFAULTS_KEY_PRIMARY_HOTKEY,
            "cmd_l+alt" if platform.system() == "Darwin" else "ctrl+alt",
        ),
        "secondary_key_combination": (DEFAULTS_KEY_SECONDARY_HOTKEY, "ctrl+shift+alt+t"),
        "language": (DEFAULTS_KEY_LANGUAGE, "ru"),
    }

    for attr, (key, hardcoded) in _str_settings.items():
        value = getattr(args, attr)
        if value is not None:
            _save_defaults_str(key, value)
        else:
            saved = _load_defaults_str(key)
            setattr(args, attr, saved if saved is not None else hardcoded)

    # max_time: optional float (None = без лимита, задаётся только через меню)
    if args.max_time is not None:
        _save_defaults_optional_float(DEFAULTS_KEY_MAX_TIME, args.max_time)
    else:
        args.max_time = _load_defaults_optional_float(DEFAULTS_KEY_MAX_TIME, 30)


def parse_args():
    """Разбирает аргументы командной строки.

    Returns:
        Пространство имен argparse с настройками запуска приложения.

    Raises:
        SystemExit: Если передана некорректная комбинация клавиш.
        ValueError: Если выбран несовместимый язык для модели с суффиксом `.en`.
    """
    parser = argparse.ArgumentParser(
        description=("Приложение диктовки на базе MLX Whisper. По умолчанию комбинация cmd+option запускает и останавливает диктовку.")
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="Локальный путь к модели MLX или Hugging Face repo для распознавания.",
    )
    parser.add_argument(
        "-k",
        "--key_combination",
        type=str,
        default=None,
        help=(
            "Комбинация клавиш для запуска и остановки приложения. "
            "Поддерживаются несколько модификаторов одновременно. "
            "Примеры: cmd_l+alt, cmd_l+shift+space, ctrl+shift+alt+t. "
            "Регистр не важен, можно писать Ctrl+Shift+Alt+T. "
            "Допустимые алиасы: Control=ctrl, Option=alt, Command=cmd. "
            "По умолчанию: cmd_l+alt на macOS и ctrl+alt на остальных платформах."
        ),
    )
    parser.add_argument(
        "--secondary_key_combination",
        type=str,
        default=None,
        help=(
            "Дополнительная комбинация клавиш для тех же действий запуска и остановки записи. "
            "По умолчанию: ctrl+shift+alt+t. Укажите пустую строку, чтобы отключить."
        ),
    )
    parser.add_argument(
        "--k_double_cmd",
        action="store_true",
        help=(
            "Если флаг включен, приложение использует двойное нажатие правой Command "
            "для старта записи и одиночное нажатие для остановки. "
            "Параметр --key_combination при этом игнорируется."
        ),
    )
    parser.add_argument(
        "-l",
        "--language",
        type=str,
        default=None,
        help=(
            'Двухбуквенный код языка, например "en" или "ru", который помогает '
            "улучшить точность распознавания. Это особенно полезно для более компактных моделей. "
            "Без явного указания языка Whisper пытается определить его автоматически, "
            "но на коротких фразах может ошибаться и галлюцинировать. "
            "По умолчанию: ru. "
            "Полный список языков есть в официальном списке Whisper: "
            "https://github.com/openai/whisper/blob/main/whisper/tokenizer.py."
        ),
    )
    parser.add_argument(
        "-t",
        "--max_time",
        type=float,
        default=None,
        help=(
            "Максимальная длительность записи в секундах. "
            "После этого времени приложение автоматически остановит запись. "
            "По умолчанию: 30 секунд."
        ),
    )

    args = parser.parse_args()

    _resolve_persistent_settings(args)

    if args.secondary_key_combination is not None and not args.secondary_key_combination.strip():
        args.secondary_key_combination = None

    if args.k_double_cmd and args.secondary_key_combination:
        if "--secondary_key_combination" in sys.argv:
            parser.error("Параметр --secondary_key_combination нельзя использовать вместе с --k_double_cmd.")
        args.secondary_key_combination = None

    if not args.k_double_cmd:
        try:
            args.key_combination = normalize_key_combination(args.key_combination)
            if args.secondary_key_combination:
                args.secondary_key_combination = normalize_key_combination(args.secondary_key_combination)
                if args.secondary_key_combination == args.key_combination:
                    parser.error("Дополнительный хоткей должен отличаться от основного.")
        except ValueError as error:
            parser.error(str(error))

    if args.language is not None:
        args.language = args.language.split(",")

    if args.model.endswith(".en") and args.language is not None and any(lang != "en" for lang in args.language):
        raise ValueError("Для модели с суффиксом .en нельзя указывать язык, отличный от английского.")

    return args


def main():
    """Запускает приложение диктовки и глобальные обработчики клавиш."""
    setup_logging()

    args = parse_args()

    accessibility_granted = request_accessibility_permission()
    input_monitoring_granted = request_input_monitoring_permission()
    LOGGER.info("🔓 Accessibility: %s, Input Monitoring: %s", accessibility_granted, input_monitoring_granted)

    if not accessibility_granted:
        warn_missing_accessibility_permission()
    if input_monitoring_granted is False:
        warn_missing_input_monitoring_permission()

    transcriber = SpeechTranscriber(args.model)
    recorder = Recorder(transcriber)

    app = StatusBarApp(
        recorder,
        args.model,
        format_hotkey_status(args.key_combination, use_double_cmd=args.k_double_cmd),
        args.language,
        args.max_time,
        key_combination=args.key_combination if not args.k_double_cmd else None,
        secondary_hotkey_status=format_hotkey_status(args.secondary_key_combination) if args.secondary_key_combination else "не задан",
        secondary_key_combination=args.secondary_key_combination,
    )
    if args.k_double_cmd:
        key_listener = DoubleCommandKeyListener(app)
        listener = keyboard.Listener(
            on_press=key_listener.on_key_press,
            on_release=key_listener.on_key_release,
        )
        listener.start()
        app.key_listener = listener
    else:
        key_listener = MultiHotkeyListener(app, [args.key_combination, args.secondary_key_combination])
        key_listener.start()
        app.key_listener = key_listener

    print(f"Запуск с моделью: {args.model}")
    if args.k_double_cmd:
        print("Хоткей: двойное нажатие правой Command для старта и одиночное для остановки")
    else:
        print(f"Основной хоткей: {args.key_combination}")
        if args.secondary_key_combination:
            print(f"Дополнительный хоткей: {args.secondary_key_combination}")
    app.run()


if __name__ == "__main__":
    main()
