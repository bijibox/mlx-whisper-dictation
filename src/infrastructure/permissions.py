"""Разрешения macOS и системные утилиты приложения Dictator.

Проверка и запрос Accessibility, Input Monitoring, уведомления,
открытие System Settings и информация об активном приложении.
"""

import ctypes
import logging
import platform
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import AppKit
import objc
import Quartz
import rumps
from Foundation import NSURL, NSDictionary

from ..domain.constants import Config

LOGGER = logging.getLogger(__name__)


class _WorkspaceWakeObserver(AppKit.NSObject):  # type: ignore[misc]
    """Observer NSWorkspaceDidWakeNotification для Python-callback."""

    callback = objc.ivar()

    @classmethod
    def observerWithCallback_(cls, callback: Callable[[], None]) -> Any:  # noqa: N802
        """Создаёт observer и удерживает Python-callback."""
        observer = cast("Any", cls.alloc().init())
        observer.callback = callback
        return observer

    def handleWake_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает событие wake во внешний callback."""
        callback = cast("Callable[[], None] | None", getattr(self, "callback", None))
        if callback is None:
            return
        try:
            callback()
        except Exception:
            LOGGER.exception("❌ Ошибка в обработчике пробуждения системы")


class _WorkspaceSystemEventObserver(AppKit.NSObject):  # type: ignore[misc]
    """Observer системных событий сна, экранов и пользовательской сессии."""

    callback = objc.ivar()

    @classmethod
    def observerWithCallback_(cls, callback: Callable[[str], None]) -> Any:  # noqa: N802
        """Создаёт observer и удерживает Python-callback."""
        observer = cast("Any", cls.alloc().init())
        observer.callback = callback
        return observer

    def _emit_event(self, event_name: str) -> None:
        callback = cast("Callable[[str], None] | None", getattr(self, "callback", None))
        if callback is None:
            return
        try:
            callback(event_name)
        except Exception:
            LOGGER.exception("❌ Ошибка в обработчике системного события macOS: %s", event_name)

    def handleWillSleep_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает событие ухода системы в sleep."""
        self._emit_event("will_sleep")

    def handleDidWake_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает событие пробуждения системы."""
        self._emit_event("did_wake")

    def handleScreensDidSleep_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает событие сна экранов."""
        self._emit_event("screens_did_sleep")

    def handleScreensDidWake_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает событие пробуждения экранов."""
        self._emit_event("screens_did_wake")

    def handleSessionDidResignActive_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает событие деактивации пользовательской сессии."""
        self._emit_event("session_did_resign_active")

    def handleSessionDidBecomeActive_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает событие возврата пользовательской сессии."""
        self._emit_event("session_did_become_active")


class _WorkspaceApplicationObserver(AppKit.NSObject):  # type: ignore[misc]
    """Observer NSWorkspaceDidActivateApplicationNotification для Python-callback."""

    callback = objc.ivar()

    @classmethod
    def observerWithCallback_(cls, callback: Callable[[dict[str, str | int] | None], None]) -> Any:  # noqa: N802
        """Создаёт observer и удерживает Python-callback."""
        observer = cast("Any", cls.alloc().init())
        observer.callback = callback
        return observer

    def handleApplicationActivate_(self, _notification: Any) -> None:  # noqa: N802
        """Пробрасывает смену активного приложения во внешний callback."""
        callback = cast(
            "Callable[[dict[str, str | int] | None], None] | None",
            getattr(self, "callback", None),
        )
        if callback is None:
            return
        try:
            callback(frontmost_application_info())
        except Exception:
            LOGGER.exception("❌ Ошибка в обработчике смены активного приложения")


def notify_user(title: str, message: str) -> None:
    """Показывает системное уведомление macOS.

    Args:
        title: Заголовок уведомления.
        message: Основной текст уведомления.
    """
    try:
        rumps.notification(title, "", message)
    except Exception as exc:
        LOGGER.log(logging.ERROR, "❌ Не удалось показать системное уведомление macOS: %s", exc)


def open_system_settings(url: str) -> bool:
    """Открывает нужный раздел System Settings по специальной ссылке macOS."""
    if platform.system() != "Darwin":
        return False

    try:
        settings_url = NSURL.URLWithString_(url)
        return bool(AppKit.NSWorkspace.sharedWorkspace().openURL_(settings_url))
    except Exception:
        LOGGER.exception("❌ Не удалось открыть System Settings: %s", url)
        return False


def open_path(path: str) -> bool:
    """Открывает файл или папку в Finder через NSWorkspace."""
    if platform.system() != "Darwin":
        return False

    normalized_path = Path(path).expanduser()
    try:
        return bool(AppKit.NSWorkspace.sharedWorkspace().openFile_(str(normalized_path)))
    except Exception:
        LOGGER.exception("❌ Не удалось открыть путь в Finder: %s", normalized_path)
        return False


def register_wake_observer(on_wake_callback: Callable[[], None]) -> Any:
    """Регистрирует observer события пробуждения macOS из sleep."""
    if platform.system() != "Darwin":
        return None

    try:
        workspace = AppKit.NSWorkspace.sharedWorkspace()
        notification_center = workspace.notificationCenter()
        notification_name = getattr(AppKit, "NSWorkspaceDidWakeNotification", None)
        if notification_center is None or notification_name is None:
            LOGGER.warning("⚠️ NSWorkspaceDidWakeNotification недоступно")
            return None

        observer = _WorkspaceWakeObserver.observerWithCallback_(on_wake_callback)
        notification_center.addObserver_selector_name_object_(
            observer,
            b"handleWake:",
            notification_name,
            None,
        )
    except Exception:
        LOGGER.exception("❌ Не удалось зарегистрировать observer пробуждения системы")
        return None
    LOGGER.info("💤 Зарегистрирован observer пробуждения системы")
    return observer


def register_system_event_observer(on_event_callback: Callable[[str], None]) -> Any:
    """Регистрирует observer событий sleep/wake экранов и пользовательской сессии."""
    if platform.system() != "Darwin":
        return None

    notifications: tuple[tuple[str, bytes, str], ...] = (
        ("NSWorkspaceWillSleepNotification", b"handleWillSleep:", "will_sleep"),
        ("NSWorkspaceDidWakeNotification", b"handleDidWake:", "did_wake"),
        ("NSWorkspaceScreensDidSleepNotification", b"handleScreensDidSleep:", "screens_did_sleep"),
        ("NSWorkspaceScreensDidWakeNotification", b"handleScreensDidWake:", "screens_did_wake"),
        ("NSWorkspaceSessionDidResignActiveNotification", b"handleSessionDidResignActive:", "session_did_resign_active"),
        ("NSWorkspaceSessionDidBecomeActiveNotification", b"handleSessionDidBecomeActive:", "session_did_become_active"),
    )

    try:
        workspace = AppKit.NSWorkspace.sharedWorkspace()
        notification_center = workspace.notificationCenter()
        if notification_center is None:
            LOGGER.warning("⚠️ NSWorkspace notificationCenter недоступен")
            return None

        observer = _WorkspaceSystemEventObserver.observerWithCallback_(on_event_callback)
        registered_events: list[str] = []
        for notification_attribute, selector, event_name in notifications:
            notification_name = getattr(AppKit, notification_attribute, None)
            if notification_name is None:
                LOGGER.warning("⚠️ %s недоступно", notification_attribute)
                continue
            notification_center.addObserver_selector_name_object_(
                observer,
                selector,
                notification_name,
                None,
            )
            registered_events.append(event_name)
    except Exception:
        LOGGER.exception("❌ Не удалось зарегистрировать observer системных событий macOS")
        return None

    LOGGER.info("🖥️ Зарегистрирован observer системных событий macOS: %s", ", ".join(registered_events))
    return observer


def register_application_activation_observer(
    on_activate_callback: Callable[[dict[str, str | int] | None], None],
) -> Any:
    """Регистрирует observer смены активного приложения macOS."""
    if platform.system() != "Darwin":
        return None

    try:
        workspace = AppKit.NSWorkspace.sharedWorkspace()
        notification_center = workspace.notificationCenter()
        notification_name = getattr(AppKit, "NSWorkspaceDidActivateApplicationNotification", None)
        if notification_center is None or notification_name is None:
            LOGGER.warning("⚠️ NSWorkspaceDidActivateApplicationNotification недоступно")
            return None

        observer = _WorkspaceApplicationObserver.observerWithCallback_(on_activate_callback)
        notification_center.addObserver_selector_name_object_(
            observer,
            b"handleApplicationActivate:",
            notification_name,
            None,
        )
    except Exception:
        LOGGER.exception("❌ Не удалось зарегистрировать observer смены активного приложения")
        return None
    LOGGER.info("🪟 Зарегистрирован observer смены активного приложения")
    return observer


def unregister_workspace_observer(observer: Any) -> None:
    """Убирает подписку NSWorkspace при завершении приложения."""
    if observer is None or platform.system() != "Darwin":
        return
    AppKit.NSWorkspace.sharedWorkspace().notificationCenter().removeObserver_(observer)


def frontmost_application_info() -> dict[str, str | int] | None:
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


def is_accessibility_trusted() -> bool:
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


def permission_preflight_status(function_name: str) -> bool | None:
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


def get_accessibility_status() -> bool | None:
    """Возвращает статус доступа к Accessibility."""
    return permission_preflight_status("AXIsProcessTrusted")


def get_input_monitoring_status() -> bool | None:
    """Возвращает статус доступа к Input Monitoring."""
    return permission_preflight_status("CGPreflightListenEventAccess")


def request_accessibility_permission() -> bool:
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


def request_input_monitoring_permission() -> bool:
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


def permission_label(status: bool | None) -> str:
    """Преобразует булев статус разрешения в строку для меню.

    Args:
        status: True, False или None.

    Returns:
        Строковое значение статуса.
    """
    if status is True:
        return Config.PERMISSION_GRANTED
    if status is False:
        return Config.PERMISSION_DENIED
    return Config.PERMISSION_UNKNOWN


def warn_missing_accessibility_permission() -> None:
    """Показывает пользователю предупреждение об отсутствии Accessibility-доступа."""
    message = (
        "Нет доступа к Accessibility для MLX Whisper Dictation. "
        "Без него не будут работать глобальный хоткей и вставка текста. "
        "Откройте System Settings -> Privacy & Security -> Accessibility и включите приложение заново."
    )
    LOGGER.error("🔐 %s", message)
    open_system_settings(Config.ACCESSIBILITY_SETTINGS_URL)
    notify_user("MLX Whisper Dictation", message)


def warn_missing_input_monitoring_permission() -> None:
    """Показывает пользователю предупреждение об отсутствии Input Monitoring."""
    message = (
        "Нет доступа к Input Monitoring для MLX Whisper Dictation. "
        "Без него macOS может блокировать глобальный хоткей или синтетический ввод. "
        "Откройте System Settings -> Privacy & Security -> Input Monitoring и включите приложение заново."
    )
    LOGGER.error("🔐 %s", message)
    open_system_settings(Config.INPUT_MONITORING_SETTINGS_URL)
    notify_user("MLX Whisper Dictation", message)
