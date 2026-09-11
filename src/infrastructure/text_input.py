"""Runtime-вставка текста и работа с буфером обмена через macOS API."""

from __future__ import annotations

import importlib
import logging
import time
from typing import TYPE_CHECKING, Any

import AppKit
import Quartz

from ..domain.constants import Config
from ..domain.transcription import TextInputContext

if TYPE_CHECKING:
    from collections.abc import Callable

LOGGER = logging.getLogger(__name__)

_MAX_CONTEXT_CHARACTERS = 100_000


def read_text_input_context() -> TextInputContext | None:
    """Читает текст и выделение активного поля через AX, не меняя поле и буфер.

    Защищённые, слишком большие и неподдерживаемые поля пропускаются.
    Диапазоны AX измеряются в кодовых единицах UTF-16, включая пары для emoji.
    """
    try:
        hi = importlib.import_module("HIServices")

        def unavailable(reason: str) -> TextInputContext | None:
            LOGGER.info("Контекстная пунктуация пропущена: %s", reason)
            return None

        if not hi.AXIsProcessTrusted():
            return unavailable("нет разрешения Accessibility")
        system_wide = hi.AXUIElementCreateSystemWide()
        hi.AXUIElementSetMessagingTimeout(system_wide, 0.15)

        def attribute(element: Any, name: str) -> Any:
            err, value = hi.AXUIElementCopyAttributeValue(element, name, None)
            return value if err == 0 else None

        workspace = AppKit.NSWorkspace.sharedWorkspace()
        frontmost = workspace.frontmostApplication()
        pid = frontmost.processIdentifier() if frontmost is not None else None
        focus_source = hi.AXUIElementCreateApplication(pid) if pid is not None else system_wide
        hi.AXUIElementSetMessagingTimeout(focus_source, 0.15)
        focused = attribute(focus_source, "AXFocusedUIElement")
        if focused is None:
            focus_source = system_wide
            focused = attribute(focus_source, "AXFocusedUIElement")
        if focused is None:
            return unavailable("приложение не предоставило сфокусированное поле")
        hi.AXUIElementSetMessagingTimeout(focused, 0.15)
        if attribute(focused, "AXRole") not in {"AXTextField", "AXTextArea", "AXComboBox"}:
            return unavailable("сфокусирован неподдерживаемый элемент")
        if attribute(focused, "AXSubrole") == "AXSecureTextField":
            return unavailable("защищённое поле")
        value = attribute(focused, "AXValue")
        if not isinstance(value, str) or len(value) > _MAX_CONTEXT_CHARACTERS:
            return unavailable("текст недоступен или превышает лимит размера")
        selection = attribute(focused, "AXSelectedTextRange")
        if selection is None:
            return unavailable("приложение не предоставило диапазон выделения")
        ok, selected_range = hi.AXValueGetValue(selection, hi.kAXValueCFRangeType, None)
        if not ok or selected_range is None:
            return unavailable("не удалось декодировать диапазон выделения")
        # PyObjC возвращает CFRange как пару чисел, а не объект с атрибутами.
        start, length = (int(part) for part in selected_range)
        encoded = value.encode("utf-16-le")
        if start < 0 or length < 0 or (start + length) * 2 > len(encoded):
            return unavailable("диапазон выделения выходит за границы текста")
        before = encoded[: start * 2].decode("utf-16-le")
        after = encoded[(start + length) * 2 :].decode("utf-16-le")
        current_app = workspace.frontmostApplication()
        current_pid = current_app.processIdentifier() if current_app is not None else None
        if current_pid != pid or attribute(focus_source, "AXFocusedUIElement") != focused:
            return unavailable("фокус изменился во время чтения")
        LOGGER.info("Контекст поля прочитан: до=%s, после=%s, выделение=%s", len(before), len(after), length > 0)
        return TextInputContext(before, after, length > 0)
    except Exception:
        # Содержимое поля и исключения AX могут содержать чужой текст: не пишем их в лог.
        LOGGER.info("Контекстная пунктуация пропущена: ошибка чтения AX")
        return None


def read_clipboard() -> str | None:
    """Читает текстовое содержимое из системного буфера обмена."""
    pasteboard = AppKit.NSPasteboard.generalPasteboard()
    result: str | None = pasteboard.stringForType_(AppKit.NSPasteboardTypeString)
    return result


def copy_to_clipboard(text: str) -> None:
    """Копирует текст в системный буфер обмена."""
    pasteboard = AppKit.NSPasteboard.generalPasteboard()
    pasteboard.clearContents()
    pasteboard.setString_forType_(text, AppKit.NSPasteboardTypeString)


def type_text_via_cgevent(
    text: str,
    *,
    frontmost_app_info: Callable[[], Any | None] | None = None,
) -> None:
    """Вставляет текст через отправку Unicode-символов посредством CGEvent."""
    time.sleep(0.05)
    active_app = frontmost_app_info() if frontmost_app_info is not None else None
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

    for i in range(0, len(text), Config.CGEVENT_UNICODE_CHUNK_SIZE):
        chunk = text[i : i + Config.CGEVENT_UNICODE_CHUNK_SIZE]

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

        if i + Config.CGEVENT_UNICODE_CHUNK_SIZE < len(text):
            time.sleep(Config.CGEVENT_CHUNK_DELAY)


def insert_text_via_ax(text: str) -> None:
    """Вставляет текст через macOS Accessibility API."""
    hiservices = importlib.import_module("HIServices")
    system_wide = hiservices.AXUIElementCreateSystemWide()

    err, focused_element = hiservices.AXUIElementCopyAttributeValue(system_wide, hiservices.kAXFocusedUIElementAttribute, None)
    if err != 0 or focused_element is None:
        raise RuntimeError(f"Не удалось получить сфокусированный UI-элемент (AXError={err})")

    err = hiservices.AXUIElementSetAttributeValue(focused_element, hiservices.kAXSelectedTextAttribute, text)
    if err != 0:
        raise RuntimeError(f"Не удалось записать текст через AX API (AXError={err})")


def send_cmd_v(*, frontmost_app_info: Callable[[], Any | None] | None = None) -> None:
    """Отправляет системные keyboard events для Cmd+V."""
    time.sleep(0.05)
    active_app = frontmost_app_info() if frontmost_app_info is not None else None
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

    command_down = Quartz.CGEventCreateKeyboardEvent(event_source, Config.KEYCODE_COMMAND, True)
    paste_down = Quartz.CGEventCreateKeyboardEvent(event_source, Config.KEYCODE_V, True)
    paste_up = Quartz.CGEventCreateKeyboardEvent(event_source, Config.KEYCODE_V, False)
    command_up = Quartz.CGEventCreateKeyboardEvent(event_source, Config.KEYCODE_COMMAND, False)

    if not all((command_down, paste_down, paste_up, command_up)):
        raise RuntimeError("Не удалось создать keyboard events для Cmd+V")

    Quartz.CGEventSetFlags(command_down, Quartz.kCGEventFlagMaskCommand)
    Quartz.CGEventSetFlags(paste_down, Quartz.kCGEventFlagMaskCommand)
    Quartz.CGEventSetFlags(paste_up, Quartz.kCGEventFlagMaskCommand)

    Quartz.CGEventPost(Quartz.kCGHIDEventTap, command_down)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, paste_down)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, paste_up)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, command_up)
